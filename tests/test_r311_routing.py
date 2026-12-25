import json
import struct

import pytest
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
import torch
from transformers import PreTrainedTokenizerFast
import zstandard

from quantkit_r3 import cli, data, pipeline
from quantkit_r3.freeform_policy import apply_codec_defaults
from quantkit_r3.task import _target, load_task
from quantkit_p45 import data as p45_data
from quantkit_p45.training_rows import read_training_rows


@pytest.fixture
def small_cli_task(tmp_path, monkeypatch):
    source = tmp_path/'cache/models/test--small'
    source.mkdir(parents=True)
    (source/'config.json').write_text('{"tie_word_embeddings": false}')
    weights = {'block.weight': torch.randn((4,128)).bfloat16(), 'lm_head.weight': torch.randn((4,128)).bfloat16()}
    save_file(weights,source/'model.safetensors')
    monkeypatch.setenv('SN56_CACHE_ROOT',str(tmp_path/'cache'))
    monkeypatch.setenv('SN56_CHECKPOINTS_ROOT',str(tmp_path/'checkpoints'))
    monkeypatch.setenv('SN56_DEADLINE_FROM_NOW','1')
    monkeypatch.setenv('SN56_KEEPER','0')
    monkeypatch.setenv('SN56_VERBOSE','1')
    monkeypatch.setenv('SN56_FREEFORM_CODE','auto')
    for key in ('SN56_FREEFORM_LOSSLESS_BF16','SN56_FREEFORM_LINEAR_MANTISSA_BITS',
                'SN56_FREEFORM_LINEAR_GROUP_BITS','SN56_FREEFORM_LINEAR_GROUP_SIZE','SN56_FREEFORM_LINEAR_GROUP_AFFINE',
                'SN56_FREEFORM_LINEAR_GROUP_SCALE_PLANES','SN56_RULES1228_CODECS','SN56_E8_LAST_ROW','SN56_E8_ODD_ABS'):
        monkeypatch.delenv(key,raising=False)
    monkeypatch.delenv('SN56_STARTED_AT',raising=False)
    args = ['--task-id','test','--model','test/small','--task-type','QuantFreeformTask',
            '--expected-repo-name','payload','--hours-to-complete','0.1']
    return args,tmp_path/'checkpoints/test/payload'


def set_nats_target(monkeypatch, budget, cap_nats, curvature, **fields):
    monkeypatch.setenv('QUANT_TARGET', json.dumps(dict(reference_loss=0.5, penalty_unit='nats',
                                                        budget_nats=budget, cap_nats=cap_nats,
                                                        penalty_curvature_nats=curvature, **fields)))


@pytest.mark.parametrize('budget', [0., .01, .02, .03, .04, .05])
@pytest.mark.parametrize('legacy', [False, True])
def test_r310_training_routes(small_cli_task, monkeypatch, budget, legacy):
    # Run the CLI and real dispatcher. Stub GPU work, including the encoder
    # used to test the measured-size decision on the legacy branch.
    import math
    from quantkit_r3 import e2e_run, ffq, grouped_search
    from quantkit_r3.manifest import valid_output
    from quantkit_r3.modelio import BaseModel

    args, out = small_cli_task
    model = load_task(args).model_dir
    (model/'config.json').write_text(json.dumps(dict(
        model_type='llama' if legacy else 'qwen2', vocab_size=32000, tie_word_embeddings=False)))
    calib = model.parent/'calibration.json'
    calib.write_text('{}')
    monkeypatch.setenv('QUANT_CALIBRATION_PATH', str(calib))
    args[args.index('--hours-to-complete') + 1] = '1.0'
    monkeypatch.setenv('SN56_RULES1228_CODECS', '1')
    monkeypatch.setenv('SEP_R3_LATENT', 'late')
    monkeypatch.setenv('SN56_R3_CHALLENGERS', '1')
    monkeypatch.setenv('SN56_FREEFORM_CODE', 'main')
    monkeypatch.setattr(BaseModel, 'n_params', lambda self: 7_000_000_000)
    cap = 2*budget or .01
    set_nats_target(monkeypatch, budget, cap, 4/(cap-budget)**2)
    monkeypatch.setattr(pipeline, 'device', lambda: 'cuda')
    calls = []
    low = budget <= .01

    def search(*args, **kwargs):
        calls.append('group')
        return []
    monkeypatch.setattr(grouped_search, 'search', search)

    def write(path, *args, **kwargs):
        path.write_bytes(b'x'*128)
        return 128
    monkeypatch.setattr(ffq, 'write', write)
    monkeypatch.setattr(ffq, 'write_fallback', write)

    def sep(task, base, state, publish, *, handoff, score_ceiling):
        assert valid_output(out)
        assert score_ceiling == (math.log(state['size']) if low else math.inf)
        assert (task.seconds_left() > 3400) == low
        calls.append('sep')
        return True
    monkeypatch.setattr(pipeline, 'run_sep', sep)

    def legacy_qat(task, base, log, publish, **kwargs):
        assert kwargs["guarded"] == low
        assert valid_output(out)
        assert (task.seconds_left() > 3400) == low
        if low:
            old = (out/'quant_manifest.json').read_bytes()
            assert publish({}, {}, {}, penalty=1000.) is None
            assert old == (out/'quant_manifest.json').read_bytes() and valid_output(out)
            assert publish({}, {}, {}, penalty=1.) == 128
            best = (out/'quant_manifest.json').read_bytes()
            assert best != old and valid_output(out)
            assert publish({}, {}, {}, penalty=1.) is None
            assert best == (out/'quant_manifest.json').read_bytes() and valid_output(out)
            assert len(list(out.glob('*.qkf'))) == 1
        calls.append('legacy')
        return True
    monkeypatch.setattr(e2e_run, 'run_e2e_freeform', legacy_qat)
    # Stub the challenger only. The codec must still launch its compiler on a cold start.
    from types import SimpleNamespace
    monkeypatch.setattr('quantkit_r3.challengers.gate.subprocess', SimpleNamespace(run=lambda *a, **kw: None))
    assert cli.main(args) == 0
    assert calls == (['group'] if low else []) + ['legacy' if legacy else 'sep']


@pytest.mark.parametrize('stop', ['short', 'disabled', 'cpu', 'missing_calibration', 'failed_sep'])
def test_low_qat_keeps_file_if_no_update(small_cli_task, monkeypatch, stop):
    from quantkit_r3 import grouped_search
    from quantkit_r3.manifest import valid_output
    args, out = small_cli_task
    model = load_task(args).model_dir
    calib = model.parent/'calibration.json'
    calib.write_text('{}')
    if stop != 'missing_calibration':
        monkeypatch.setenv('QUANT_CALIBRATION_PATH', str(calib))
    monkeypatch.setenv('SN56_RULES1228_CODECS','1')
    monkeypatch.setenv('SN56_R3_LOW_QAT','0' if stop=='disabled' else '1')
    args[args.index('--hours-to-complete') + 1] = '.1' if stop == 'short' else '.3'
    set_nats_target(monkeypatch, 0, .01, 40000)
    monkeypatch.setattr(pipeline, 'device', lambda: 'cpu' if stop=='cpu' else 'cuda')
    monkeypatch.setattr(grouped_search, 'search', lambda *a, **kw: [])
    calls = []
    def fail(*args, **kwargs):
        calls.append('sep')
        raise RuntimeError('simulated failed refinement')
    monkeypatch.setattr('quantkit_r3.sep_freeform.run_sep_freeform', fail)
    assert cli.main(args) == 0
    assert valid_output(out)
    assert calls == (['sep'] if stop=='failed_sep' else [])
