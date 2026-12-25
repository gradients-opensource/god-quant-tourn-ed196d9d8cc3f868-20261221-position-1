"""Run inside the trainer with TRITON_INTERPRET=1, PYTHONPATH=/app, CPU only."""
import json
import math
import os
from types import SimpleNamespace
from unittest.mock import patch

import torch
from quantkit import cli, qat, distill, distill_triton, qat_run
from quantkit.quant import quantize_rtn, _qrange
from quantkit.inplace import InplaceLinear, Clock
from quantkit.task import load_task, FIXED, FREEFORM
from quantkit.unified import ar_peak, LatentGain, recipe_bits

FORMATS = [(2,False,32), (2,False,64), (2,False,128), (2,True,64), (3,False,128), (3,True,128)]


def task(bits, sym, group, kind=FIXED):
    spec = json.dumps(dict(weight_bits=bits, symmetric=sym, group_size=group))
    return load_task(['--task-id', 'synthetic', '--expected-repo-name', 'local', '--model', 'mock',
                      '--hours-to-complete', '1', '--task-type', kind, '--quant-spec', spec])


def check_policy():
    for bits, sym, group in FORMATS:
        with patch.dict(os.environ, {}, clear=True):
            t = task(bits, sym, group)
            cli.fixed_recipe_defaults(t)
            assert recipe_bits(t) == bits
            assert [os.environ['SN56_'+k] for k in ('SEED','EMA_HALF','EMA_FROM','EMA_USE','EMA_EVERY','QAT_FP32_HEAD')] == ['1','200','0.5','200','4','1']
            if bits == 3:
                assert qat_run.gen_auto_mult(t, [], 0, print) == 1
                assert os.environ['SN56_GEN_AUTO_MULTS'] == '1,1,1'
                assert os.environ['SN56_GEN_TOKENS'] == '3200000'
            else:
                assert os.environ['SN56_GEN_AUTO'] == os.environ['SN56_GEN_SIDE'] == '1'
                assert 'SN56_GEN_AUTO_MULTS' not in os.environ
                assert 'SN56_GEN_TOKENS' not in os.environ
    for other in [task(2,False,64,FREEFORM), task(4,False,128)]:
        assert recipe_bits(other) == 0
    scales = {'a': SimpleNamespace(scale=torch.tensor([.5])),
              'b': SimpleNamespace(scale=torch.tensor([1.,2.,3.,4.]))}
    assert ar_peak(scales, print) == .008
    for ce, expected in [(.37068, 1.), (.41047, 1.), (.81451, 1.12136), (1.00025, 1.3071), (2., 4/3)]:
        gain = LatentGain(print)
        for step in range(1, 6001):
            mult = 1. if step <= 200 else max(.1, .5+.5*math.cos(math.pi*(step-200)/5800))
            weight = gain.apply(step, mult)
            wanted = mult * (1 + (expected - 1) * min(1., max(0., (step - 200) / 200)))
            assert abs(weight - wanted) < 4e-6
            if step % 50 == 0:
                gain.observe(step, ce)

def check_loss(bits, width, scale=1., cap=0.):
    n = 8
    i = torch.arange(n)
    t = torch.randn(n,width)
    t[i,i] = math.log(width)+torch.linspace(-1.5,4.0,n)
    s = t+torch.randn_like(t)*.6
    s[i,i] += torch.tensor([-3.,3.,-1.,1.,-.7,-.9,.1,-2.])
    s.requires_grad_()
    y = i.clone()
    y[-2] = t[-2].topk(2).indices[-1]
    lab = torch.tensor([1.,1.,1.,1.,1.,0.,1.,.3*.9/(.1*.7)])
    weights = torch.rand(n)
    z = torch.eye(n)
    def logits(x):
        x = x.double()*scale
        return cap*torch.tanh(x/cap) if cap else x
    ls, lt = [logits(x).log_softmax(-1) for x in (s,t)]
    p = lt[i,y].exp()
    keep = torch.ones_like(s,dtype=torch.bool)
    keep[i,y] = False
    a,b = [logits(x)[keep].view(n,-1).log_softmax(-1) for x in (t,s)]
    nt = .5*p*((1-p)/.1).clamp_max(1)*(a.exp()*(a-b)).sum(1)
    dest = ls if bits == 2 else (.1*lt.exp()+.9*ls.exp()).log()
    base = (lt.exp()*(lt-dest)).sum(1)
    alpha = torch.full_like(lab, .1, dtype=torch.float64)
    if bits == 2:
        alpha[(lab == 1) & (lt.exp().amax(1) < .5)] = .2
    expected = (weights*(-alpha*lab*ls[i,y]+(1.-alpha)*(base+nt))).sum()
    ref = torch.autograd.grad(expected,s)[0]
    # CUDA libdevice.tanh needs offline compilation for capped Triton kernels.
    for path in (('eager',) if cap else ('triton', 'eager')):
        if path=='triton':
            with patch.object(distill_triton, '_skew_tiles', None) if bits == 2 else patch.dict(os.environ, {}):
                c,k,_ = distill_triton.chunk_losses(bits,s.T,t.T,z,z,y,weights,scale,cap,0.,lab,False)
        else:
            c,k,_ = qat.chunked_losses(s.T,t.T,z,z,y,weights,chunk=5,logit_scale=scale,softcap=cap,lab=lab,distill_bits=bits)
        actual = .1*c+.9*k
        grad = torch.autograd.grad(actual,s)[0]
        print('W', bits, path, width, 'error', abs(actual.item()-expected.item()), (grad-ref).abs().max().item())
        torch.testing.assert_close(actual,expected.float(),rtol=2e-5,atol=2e-5)
        torch.testing.assert_close(grad,ref,rtol=2e-5,atol=2e-5)


def check_conf():
    # First row is exactly the threshold. The other rows cover ordinary,
    # generated/prompt, boosted short, and high-confidence labels.
    t = torch.tensor([[0.,0.],[0.,0.],[0.,0.],[0.,0.],[0.,4.]])
    s = torch.ones_like(t)
    for width,expected in ((2,0),(3,2)):
        eye = torch.eye(5)
        lab = torch.tensor([1.,1.,0.,27./7.,1.])
        teacher = torch.nn.functional.pad(t,(0,width-2))
        student = torch.nn.functional.pad(s,(0,width-2))
        for fn in (distill_triton.w2, distill.w2):
            _,_,n = fn(student.T,teacher.T,eye,eye,torch.zeros(5,dtype=torch.long),
                       torch.ones(5),1.,0.,0.,lab,False)
            assert n.item() == expected, (fn, width, n)


def check_format(bits,sym,g):
    lin = torch.nn.Linear(256,1024,bias=False)
    obj = quantize_rtn(lin.weight.detach(),bits,g,symmetric=sym)
    q = InplaceLinear(lin,obj,*_qrange(bits),Clock(dev='cpu'),use_compile=False,unit_bits=15-bits,latent=True,v32=True)
    ema = qat.InplaceEMA([q],[200],4,.5)
    ema.update(4,.5)
    q.X.add_(200)
    q.scale.mul_(1.02)
    q.requant()
    ema.update(8,.75)
    live = q.weight.clone()
    ema.swap(0)
    assert ema.n==1 and not torch.equal(q.weight,live)
    assert q.scale.shape==(1024,256//g) and torch.isfinite(q.weight).all()
    x = torch.randn(8,256)
    s = (x@q.weight.detach().float().T).requires_grad_()
    t = x@lin.weight.detach().T
    eye = torch.eye(8)
    c,k,_ = distill_triton.chunk_losses(bits,s.T,t.T,eye,eye,torch.arange(8),torch.ones(8),1.,0.,0.,torch.ones(8),False)
    loss = .1*c+.9*k
    grad, = torch.autograd.grad(loss,s)
    assert torch.isfinite(loss) and torch.isfinite(grad).all() and grad.abs().max()>0
    ema.swap(0)
    assert torch.equal(q.weight,live)
    print('PASS',bits,'sym' if sym else 'asym',g)


if __name__ == '__main__':
    torch.manual_seed(562)
    check_policy()
    check_conf()
    for bits in (2,3):
        for width in (63,1024,2057,64320):
            check_loss(bits, width, .8 if width==63 else 1.)
        check_loss(bits, 2057, .8, 30.)
    for args in FORMATS:
        check_format(*args)
