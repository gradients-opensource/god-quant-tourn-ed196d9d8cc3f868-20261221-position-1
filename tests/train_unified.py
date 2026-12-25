"""Exercise both branches in the real QAT loop on a tiny synthetic CPU model."""
from types import SimpleNamespace
from unittest.mock import patch
import copy
import math
import os

import torch
from torch import nn
from quantkit import qat, unified
from quantkit.inplace import Clock, InplaceLinear
from quantkit.quant import quantize_rtn, _qrange


class Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(64,128)
        self.layers = nn.ModuleList([nn.Linear(128,128,bias=False)])

    def forward(self, input_ids, use_cache=False):
        return SimpleNamespace(last_hidden_state=self.layers[0](self.embedding(input_ids)))


class History(Clock):
    def start(self, t, lr, lrs, *args):
        self.lrs_by_step[t] = lr, lrs
        super().start(t, lr, lrs, *args)


def run(bits, generated=False):
    torch.manual_seed(56)
    student = nn.Module()
    student.config = SimpleNamespace(num_attention_heads=2,hidden_size=128,model_type='tiny')
    student.model = Body()
    student.lm_head = nn.Linear(128,64,bias=False)
    student.bfloat16()
    teacher = copy.deepcopy(student).eval().requires_grad_(False)
    lin = student.model.layers[0]
    obj = quantize_rtn(lin.weight.detach(),bits,128,symmetric=bits==3)
    clock = History(dev='cpu')
    clock.lrs_by_step = {}
    q = InplaceLinear(lin,obj,*_qrange(bits),clock,use_compile=False,unit_bits=15-bits,latent=True,v32=True)
    student.model.layers[0] = q
    examples = [([1,2,3,4,5,6],[-100,-100,-100,4,5,6]), ([1,2,8,9],[-100,-100,8,9])]
    if bits==2 or generated:
        examples.append(([1,2,3,7,9],[-100,-100,-100,7,9]))
    cfg = qat.QATConfig(seconds=float('inf'),max_steps=405,batch_tokens=64,accum=1,
                        lr=1e-5,lr_rest=0.,prompt_kl=.3,ce_weight=.1,compile=False,
                        compile_layers=False,distill_bits=bits,seed=1)
    with patch.dict(os.environ,unified.defaults(bits)), patch.object(qat,'_CE_LABELS_ONLY',True), \
            patch.object(qat,'NOSWITCH_FROM',2 if bits==2 or generated else None), patch.object(qat,'_CE_SHORT',.3):
        logs = []
        qat.train(student,teacher,{'model.layers.0.weight':q},examples,cfg,clock=clock,log=logs.append)
    own = [x for x in logs if x.startswith('OwnCE step=')]
    assert len(own) == (4 if generated else 0), own
    for msg in own:
        fields = dict(p.split('=') for p in msg.split()[1:])
        share = float(fields['share'])
        assert 0 < share < 1
        assert math.isclose(float(fields['raw']) / share, float(fields['corrected']), rel_tol=1e-8)
        print(msg)
    assert cfg.ema_selected and cfg.ema.n>0
    assert len(clock.lrs_by_step)==405
    for step, (weight, scale) in clock.lrs_by_step.items():
        ramp = min(1,max(0,step-200)/200) if bits==3 else 0
        assert math.isclose(weight / scale, 10*(1+ramp/3))
    assert torch.isfinite(q.weight).all()
    print('PASS W',bits,'405 steps + EMA final')


for bits in (2,3):
    run(bits)

run(3, generated=True)
