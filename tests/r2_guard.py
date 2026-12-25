"""Exercise the keeper's R2 publication boundary with real manifests and safetensors."""
import os,json,tempfile,signal,time
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from quantkit.task import Task, QuantSpec, FIXED
from quantkit import r2_guard as g, fixed,manifest,cli,pipeline

def attempt(scenario, bits=2, sym=False, group=64):
    with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, SN56_CHECKPOINTS_ROOT=tmp,SN56_EMA_USE='200'):
        dest=Path(tmp)/'task'/'out'
        task=Task('task',FIXED,'x',Path(tmp),Path(tmp),{},dest,time.time()+1500,QuantSpec(bits,'bf16',group,sym),None,None)
        state={'x.weight_packed':torch.ones(2,1,dtype=torch.int32),'x.weight_scale':torch.ones(2,1,dtype=torch.bfloat16),'x.weight_shape':torch.tensor([2,32])}
        if not sym:state['x.weight_zero_point']=torch.zeros(1,1,dtype=torch.int32)
        def fake_main(_):
            out=Path(os.environ['SN56_CHECKPOINTS_ROOT'])/'task'/'out'
            files=fixed.write_checkpoint(NS(config={}),task.spec,state,out)
            stage='v0' if scenario=='rtn' else 'trained'
            manifest.write_manifest(out,'task','fixed',files,stage=stage)
            assert not dest.exists()
            if scenario in ('rtn','ar','epoch','gptq'):return 0
            if scenario=='killed' or scenario=='retry' and os.environ['SN56_ATTEMPT']=='0':
                os.kill(os.getpid(),signal.SIGKILL)
            if scenario=='oom':raise torch.cuda.OutOfMemoryError('injected')
            if scenario=='nan':state['x.weight_scale'].fill_(float('nan'))
            if scenario=='zero':state['x.weight_scale'].zero_()
            cfg=NS(ema_selected=scenario!='no_ema',ema=NS(n=0 if scenario=='empty_ema' else 5))
            ratio={'bad_cal':float('inf'),'no_cal':None,'regression':1.06}.get(scenario,1.01)
            try:g.check_final(cfg,ratio,None if scenario=='no_ar' else 1.05,state)
            except ValueError:return 1
            manifest.write_manifest(out,'other' if scenario=='wrong_task' else 'task','fixed',files,stage=g.FINAL)
            if scenario=='extra':(out/'unexpected').touch()
            if scenario=='format':(out/'config.json').write_text('{}')
            if scenario=='corrupt':
                f=out/'model.safetensors'
                f.write_bytes(b'x'*f.stat().st_size)
            if scenario=='stale':(out/'quant_manifest.json').unlink()
            if scenario=='crash_after_save':return 1
            return 0
        jobs=[]
        def worker(args,env):
            jobs.append(env.copy())
            with patch.object(pipeline,'main',fake_main):
                return cli.run_worker(args,env)
        code=g.run(task,[],worker,lambda s:None,int(scenario=='retry'),900)
        assert (code==0)==(scenario in ('success','retry')),scenario
        assert (not dest.exists()) if code else manifest.valid_output(dest)
        assert not list(dest.parent.glob('.r2-*'))
        if scenario=='retry':
            assert len(jobs)==2 and jobs[0]['SN56_LEDGER']!=jobs[1]['SN56_LEDGER']
            assert jobs[1]['SN56_QAT_BATCH']=='2048'
        print('PASS',scenario,bits,sym,group,flush=True)

for case in ('rtn','ar','epoch','gptq','killed','oom','crash_after_save','nan','zero','no_ema','empty_ema','bad_cal','no_cal','regression','no_ar','extra','format','corrupt','wrong_task','stale','retry'):
    attempt(case)
for b,s,k in ((2,False,32),(2,False,64),(2,False,128),(2,True,64),(3,True,128),(3,False,128)):
    attempt('success',b,s,k)
