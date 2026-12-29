"""Differential CPU-only tests: real algorithm files, isolated SGLang dependencies."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.pop('DVLM_DEBUG_COMMIT', None)
import contextlib, io, itertools, random, statistics, sys, time
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch
import torch

torch.set_num_threads(1)
torch.random.default_generator.manual_seed(231223)
rng = random.Random(231223)
class Base:
    def __init__(self, cfg):
        self.block_size, self.mask_id = cfg.block_size, cfg.mask_id


def load(name):
    deps = {'dllm.algorithm.base': {'DllmAlgorithm': Base},
            'dllm.config': {'DllmConfig': NS},
            'dllm.prefill_canvas': {'build_canvas_masks': lambda specs,device: (torch.empty(0),[0])},
            'model_executor.forward_batch_info': {'ForwardBatch': NS}}
    mod = ModuleType(name)
    with patch.dict(sys.modules, {'sglang.srt.'+k: NS(**v) for k,v in deps.items()}):
        path = Path(__file__).with_name(name+'.py')
        exec(compile(path.read_bytes(), str(path), 'exec'), mod.__dict__)
    return mod

old, new = load('baseline'), load('low_confidence')

def make(mod, b, mode='threshold', t=0.9, k=None):
    return mod.Algorithm(NS(block_size=b, mask_id=0, algorithm_config=dict(
        mode=mode, threshold=t, steps=max(1,b//2), commit_k=k)))
Base.prepare_inputs=lambda *args:None
class Fake:
 def __init__(self,logits):self.logits=iter(logits);self.writes=[]
 def forward(self,b,pp_proxy_tensors):
  self.writes.append(b.input_ids.clone());return NS(logits_output=NS(full_logits=next(self.logits)),can_run_graph=True)
count=0
for k,t,n,dtype,kind in itertools.product([2,3,4,6,9],[.9,1.],[1,7,64],[torch.float32,torch.bfloat16],['normal','ties','all_done','all_masked','literal','predict_mask']):
 os.environ['DVLM_FDFO_STEPS']=str(k);a=make(old,8,t=t);b=make(new,8,t=t);b.fdfo=True
 x=torch.randint(0,31,(n,8));x[torch.rand(n,8)<.7]=0;pm=torch.zeros_like(x,dtype=torch.bool)
 if kind=='literal':pm[:,:3]=True;x[:,:3]=0
 if kind=='all_done':x.fill_(1)
 if kind=='all_masked':x.zero_()
 z=torch.randn(k,n*8,31,dtype=dtype)*7;z[:,:,0]=-999
 if kind=='ties':z[:,:,1:3]=99
 if kind=='predict_mask':z[:,:,0]=99
 f=Fake(z);orig=x.clone();batch=NS(input_ids=x.view(-1),batch_size=n,dllm_prompt_mask=pm,forward_mode=NS(is_dllm_extend=lambda:True))
 _,tokens,accepted,state,_=b.run(f,batch)
 for j in range(k):
  assert torch.equal(f.writes[j].view(n,8),orig)
  done=a._step_blocks(orig,z[j].view(n,8,-1),(orig==0)&~pm,[None]*n)
 assert tokens==orig.tolist() and accepted==[8*int(d) for d in done] and state==[None]*n
 for j,ok in enumerate(done):
  if ok:assert torch.equal(f.writes[-1].view(n,8)[j],orig[j])
 count+=1
print('PASS',count,'multi-step CPU differential / final confirm checks')
