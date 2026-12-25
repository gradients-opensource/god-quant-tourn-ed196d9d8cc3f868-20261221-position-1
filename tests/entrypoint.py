"""Run the real keeper and workers on a small synthetic offline checkpoint."""
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import torch
from safetensors.torch import load_file
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
from tokenizers import Tokenizer, models, pre_tokenizers

with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    model = root/'models/demo'
    model.mkdir(parents=True)
    torch.manual_seed(56)
    config = LlamaConfig(hidden_size=128, intermediate_size=256, vocab_size=128,
                         num_attention_heads=4, num_key_value_heads=4, num_hidden_layers=1,
                         max_position_embeddings=512, tie_word_embeddings=False)
    tiny = LlamaForCausalLM(config).bfloat16()
    tiny.save_pretrained(model)
    state = tiny.state_dict()
    tok = Tokenizer(models.WordLevel({str(i):i for i in range(128)}, unk_token="0"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="0").save_pretrained(model)
    (root/'datasets').mkdir()
    (root/'datasets/Boss2_train_data.json').write_text("[]")
    for name in ('Boss2','R1','R3','W2','W3'):
        spec = name.startswith('W') or name=='Boss2'
        env = dict(os.environ, SN56_CACHE_ROOT=temp, SN56_CHECKPOINTS_ROOT=temp,
                   SN56_VERBOSE='1', SN56_V0_ONLY='1', SN56_MAX_RELAUNCH='0')
        args = [sys.executable,'-m','quantkit.cli','--task-id',name,'--model','demo',
                '--expected-repo-name','candidate','--hours-to-complete','1','--task-type',
                'QuantFixedTask' if spec else 'QuantFreeformTask']
        if name == 'Boss2':
            env.update(SN56_FIXED_CODE='peras', PERAS_VERBOSE='1', PERAS_CACHE_ROOT=temp,
                       PERAS_CHECKPOINTS_ROOT=temp, PERAS_SCRATCH=str(root/'scratch'))
            args[args.index('--hours-to-complete')+1] = '0.015'
        if spec:
            args += ['--quant-spec', json.dumps(dict(weight_bits=int(name[-1]), group_size=128,
                                                     symmetric=name=='W3'))]
        else:
            env['QUANT_TARGET'] = json.dumps(dict(reference_loss=1.,penalty_unit='nats',
                budget_nats=0.,cap_nats=.01,penalty_curvature_nats=40000.))
            if name == 'R3':
                env['SN56_P45_MAX_PARAMS'] = '1'
        dest = root/name/'candidate'
        if name in ('W2', 'W3'):
            # The CLI must never expose the deliberately untrained smoke model.
            proc = subprocess.run(args, env=env, timeout=100)
            assert proc.returncode == 1 and not dest.exists()
            print('PASS rejected v0-only CLI', name)
            continue
        subprocess.run(args, env=env, check=True, timeout=100)
        manifest = json.loads((dest/'quant_manifest.json').read_text())
        assert manifest['track'] == ('fixed' if spec else 'freeform')
        for item in manifest['files']:
            assert (dest/item['name']).stat().st_size == item['bytes'] > 0
        if spec:
            group = json.loads((dest/'config.json').read_text())['quantization_config']['config_groups']['group_0']
            assert group['weights']['num_bits'] == int(name[-1])
            assert any('weight_packed' in k for k in load_file(str(next(dest.glob('*.safetensors')))))
        else:
            assert next(dest.glob('*.qkf')).read_bytes()[:4] == (b'QKF4' if name=='R1' else b'QKF2')
            out = dest/'decoded'
            out.mkdir()
            subprocess.run([sys.executable, '/decoder/decode.py', str(dest), str(out)], check=True)
            got = load_file(str(next(out.glob('*.safetensors'))))
            assert got.keys() == state.keys()
            for key, tensor in got.items():
                assert tensor.shape == state[key].shape and torch.isfinite(tensor).all()
                if name == 'R3':
                    assert torch.equal(tensor,state[key])
        print('PASS CLI', name)
