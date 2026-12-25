import math
from types import SimpleNamespace
import os
from datetime import timedelta
import pytest
import torch
from quantkit_r3.r3_pressure import Pressure
from quantkit_r3 import sep_latent as lat


def curve(*rs):
    return list(enumerate([1.094, *rs]))


GOOD = curve(1.08, 1.068, 1.061)


def test_ctl():
    a = Pressure()
    assert a.observe(GOOD, .20, 1.072) == 0
    assert a.observe(GOOD, .32, 1.072) == .0002
    assert a.observe(GOOD, .64, 1.072) == .0003
    assert a.observe(GOOD, .77, 1.072) == .0003
    assert a.observe(curve(1.065,1.07,1.08), .8, 1.072) == .0003/4
    assert a.observe(GOOD, .85, 1.072) == 0
    assert a.observe(GOOD, .60, 1.072, gap=.02) == 0
    assert a.observe(GOOD, .80, 1.072) == 0


@pytest.mark.parametrize('data,aim',[(GOOD,1.),(GOOD,math.nan),(GOOD[:3],1.072),
                                    (curve(1.07, math.nan, 1.061),1.072)])
def test_no_pull(data,aim):
    assert Pressure(.0003).observe(data,.55,aim) == 0


def state(rate):
    p2=torch.tensor([[4,-4,0,2,-2,1,-1,0]]*8, dtype=torch.int16)
    return SimpleNamespace(u=torch.zeros_like(p2),mom=torch.zeros_like(p2,dtype=torch.bfloat16),
                            p2=p2, r3_pull=rate)


def test_opt_in(monkeypatch):
    monkeypatch.setenv('SEP_R3_LAT_EVERY','4')
    monkeypatch.setenv('SEP_R3_PRESSURE','0')
    q=state(.0003)
    a=lat.LatentOpt([q],False)
    for i in range(4):
        a.step(.4,frac=.5)
    assert q.u.count_nonzero()==0
    monkeypatch.setenv('SEP_R3_PRESSURE','1')
    a=lat.LatentOpt([q],False)
    for i in range(4):
        a.step(.4,frac=.5)
    assert (q.u==-5*q.p2.sign()).all()
    for i in range(4):
        a.step(.1,frac=.87)
    assert (q.u==-5*q.p2.sign()).all()


def ddp(rank,url):
    import torch.distributed as dist
    dist.init_process_group('gloo',init_method=url,world_size=2,rank=rank,timeout=timedelta(seconds=30))
    try:
        os.environ.update(SEP_R3_PRESSURE='1',SEP_R3_LAT_EVERY='4')
        for vote in ('1','0'):
            os.environ['SEP_R3_LAT_VOTE']=vote
            q=state(.0003 if rank==0 else 0.)
            a=lat.LatentOpt([q],True)
            for i in range(4):
                a.step(.24,SimpleNamespace(aborted=False),.5)
            assert (q.u==-5*q.p2.sign()).all()
    finally:
        dist.destroy_process_group()


def test_rank0_controls_both_ranks(tmp_path):
    torch.multiprocessing.spawn(ddp,args=((tmp_path/'init').as_uri(),),nprocs=2)
