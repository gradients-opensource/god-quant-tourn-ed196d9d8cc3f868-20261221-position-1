"""Integration checks inside the built trainer, with decoder/build.sh already run."""
import ctypes
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import load_file
from quantkit import cli
from quantkit.task import FIXED, FREEFORM
from quantkit_c72 import cli as c72, ffq as pinn
from quantkit_r3 import cli as r3, ffq as sam
from quantkit_r3.challengers import compact, train, worker


def route(root, kind, count, tpl, expected):
    # Only a model header is needed for the actual parameter-count router.
    data = json.dumps({'w': {'shape': [count, 1]}}).encode()
    (root / 'models/mock/w.safetensors').write_bytes(struct.pack('<Q', len(data)) + data)
    args = ['--task-id', 'test', '--task-type', kind, '--model', 'mock',
            '--expected-repo-name', 'out', '--hours-to-complete', '1']
    if kind == FIXED:
        args += ['--quant-spec', json.dumps(dict(weight_bits=3, symmetric=True, group_size=128))]
    env = {'SN56_CACHE_ROOT': str(root), 'SN56_VERBOSE': '1', 'SN56_LEDGER': str(root/'ledger')}
    with patch.dict(os.environ, env), patch.object(cli, '_label_share', return_value=(None, tpl)), \
            patch.object(c72, 'main', return_value='c72'), patch.object(r3, 'main', return_value='r3'), \
            patch('quantkit.r2_guard.run', return_value=0) as guard, patch.object(cli, 'run_worker', return_value=0), patch.object(cli, 'valid_output', return_value=True), \
            patch.object(os, 'execve', side_effect=StopIteration) as launch:
        try:
            result = cli.main(args)
        except StopIteration:
            py, cmd, settings = launch.call_args.args
            assert cmd == ['/opt/conda/bin/python', '-m', 'peras', *args] and py == cmd[0]
            subprocess.run([py, '-c', """from peras.fixed import pipeline, stream
assert stream.all_epochs() and stream.enabled()
assert pipeline.STAGE_WEIGHTS['polish'] == .16 and pipeline.STAGE_WEIGHTS['tail'] == .04
"""], env=settings, check=True)
            result = 'F4'
        if result == 0:
            result = 'R2' if 'SN56_GEN_TOKENS' in os.environ else 'Boss4'
        assert guard.called == (expected == 'R2')
        assert result == expected, (result, expected)
        assert ('SN56_R3_CHALLENGERS' in os.environ) == (expected == 'r3')
        for key, val in {'SEP_R3_LATENT': 'late', 'SEP_R3_LAT_EVERY': '4', 'SEP_R3_LAT_MARGIN': '0.3', 'SEP_R3_LAT_MAX_GB': '4', 'SEP_R3_LAT_VOTE': '1', 'SEP_R3_PRESSURE': '0', 'SEP_R3_RATE_LAM': '0', 'SN56_R3_LOW_QAT': '1', 'SN56_R3_PROBE': '1'}.items():
            assert os.environ.get(key) == (val if expected == "r3" else None), key
        assert ('PERAS_STAGE_WEIGHTS' in os.environ) == (expected == 'F4')
        assert ('SN56_EMA_USE' in os.environ) == (expected == 'R2')
        print('PASS route', count, tpl, expected)


def roundtrip(root, name, codec=None):
    art, out = root/name/'art', root/name/'out'
    art.mkdir(parents=True)
    out.mkdir()
    bias = torch.arange(24).bfloat16()
    if codec:
        path = art/'weights.qkf'
        writer = codec.FFWriter(path)
        # Constant 8-row columns are valid E8 points, including odd coordinates.
        d = torch.arange(-32,32,dtype=torch.int16).repeat(24,1)
        writer.add_e8('weight', None, torch.ones(24,dtype=torch.bfloat16), D=d)
        writer.add_raw('bias', bias)
        writer.close()
        weight = d.bfloat16() / 2
    else:
        path = art/'weights.l241'
        model = torch.nn.Linear(64,24).bfloat16()
        model.bias.data.copy_(bias)
        codes = torch.arange(-32,32,dtype=torch.int16).repeat(24,1) * 4
        layer = SimpleNamespace(n=24, i=64, a=torch.ones(24), b=torch.ones(64), codes=codes)
        train.pack(model, {'weight':layer}, path)
        weight = codes.bfloat16() / 4
    assert path.read_bytes()[:4] == name.encode()
    subprocess.run([sys.executable,'/decoder/decode.py',str(art),str(out)], check=True)
    restored = load_file(str(next(out.glob('*.safetensors'))))
    assert torch.equal(restored['weight'], weight) and torch.equal(restored['bias'],bias)
    print('PASS bit-exact', name)


def compile_leech():
    rtc = ctypes.CDLL('libnvrtc.so.12')
    src = Path(train.__file__).with_name('leech.cu').read_bytes()
    prog = ctypes.c_void_p()
    assert not rtc.nvrtcCreateProgram(ctypes.byref(prog), src, b'leech.cu', 0, None, None)
    opts = (ctypes.c_char_p*2)(b'--fmad=false', b'--gpu-architecture=compute_90')
    try:
        assert not rtc.nvrtcCompileProgram(prog, 2, opts)
        size = ctypes.c_size_t()
        assert not rtc.nvrtcGetPTXSize(prog,ctypes.byref(size)) and size.value > 0
    finally:
        rtc.nvrtcDestroyProgram(ctypes.byref(prog))
    print('PASS Leech24 NVRTC compute_90')


with TemporaryDirectory() as tmp:
    root = Path(tmp)
    (root/'models/mock').mkdir(parents=True)
    route(root, FREEFORM, 4_000_000_000, None, 'c72')
    route(root, FREEFORM, 4_000_000_001, None, 'r3')
    route(root, FIXED, 3_000_000_000, None, 'R2')
    route(root, FIXED, 8_000_000_000, (16,32), 'Boss4')
    route(root, FIXED, 8_000_000_000, (15,32), 'F4')
    roundtrip(root, 'QKF4', pinn)
    roundtrip(root, 'QKF2', sam)
    roundtrip(root, 'L241')
    compile_leech()


def check_fixed_dispatch():
    from quantkit import pipeline, route_probe
    from quantkit.task import QuantSpec

    class Probe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace()
            self.lm_head = torch.nn.Identity()
            self.scores = torch.nn.Parameter(torch.tensor([[-12., 0.], [0., -12.]]))

        def model(self, input_ids, **kwargs):
            return SimpleNamespace(last_hidden_state=self.scores[input_ids])

    rows = [([i % 2, 1], [-100, 1]) for i in range(32)]
    assert route_probe.template_nll(Probe(), rows, {1}, 8.) == (.5, 16, 32)
    task = SimpleNamespace(task_id='demo', output_dir=None, spec=QuantSpec(3,'bf16',128,True))
    with patch.object(pipeline,'device',return_value='cuda'), \
         patch.object(pipeline.fx,'build_state_dict',return_value={}), \
         patch.object(pipeline.fx,'write_checkpoint',return_value=[]), \
         patch.object(pipeline,'write_manifest'), patch('quantkit.qat_run.prefetch_examples'), \
         patch('quantkit.qat_run.run_qat_fixed',return_value=True) as small, \
         patch('quantkit.e2e_run.run_e2e_fixed',return_value=True) as large, \
         patch('quantkit.block_run.run_block_fixed',return_value=True) as backup:
        pipeline.run_fixed(task, SimpleNamespace(n_params=lambda: 5_000_000_000))
        small.assert_called_once()
        large.assert_not_called()
        pipeline.run_fixed(task, SimpleNamespace(n_params=lambda: 5_000_000_001))
        large.assert_called_once()
        large.return_value = False
        pipeline.run_fixed(task, SimpleNamespace(n_params=lambda: 8_000_000_000))
        backup.assert_called_once()
        small.assert_called_once()
    print('PASS template probe, R2/Boss4 boundary, E2E and block fallback')


check_fixed_dispatch()
