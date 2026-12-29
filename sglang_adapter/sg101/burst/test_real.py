import os,torch,sys,itertools
from pathlib import Path
from types import SimpleNamespace as NS
import sglang.srt.dllm.algorithm.low_confidence as alg
import sglang.srt.dllm.mixin.scheduler as sch
for mod in [alg,sch]:assert Path(mod.__file__).resolve().is_relative_to(Path.cwd()/'lib'),mod.__file__
torch.set_num_threads(1);torch.manual_seed(42)
class Runner:
 def __init__(self,n):self.kv=torch.zeros(n,8,dtype=torch.long);self.calls=0
 def forward(self,batch,pp_proxy_tensors):
  self.calls+=1;ids=batch.input_ids.view(-1,8);self.kv.copy_(ids)
  # Inputs determine the next tokens. Preserve ties and vary per-row confidence.
  idx=(ids.sum(1,keepdim=True)+torch.arange(8))%29+1
  logits=torch.zeros(len(ids),8,31,dtype=torch.bfloat16)
  logits.scatter_(2,idx.unsqueeze(2),torch.where(idx%4==0,12.,2.).bfloat16().unsqueeze(2))
  return NS(logits_output=NS(full_logits=logits.view(-1,31)),can_run_graph=True)
def simulate(x,k,t,pm):
 os.environ['DVLM_FDFO_STEPS']=str(k)
 a=alg.Algorithm(NS(block_size=8,mask_id=0,first_done_first_out_mode=True,algorithm_config={'threshold':t}));b=NS(batch_size=len(x),input_ids=x.clone().view(-1),dllm_prompt_mask=pm,forward_mode=NS(is_dllm_extend=lambda:True))
 runner=Runner(len(x));states=None;rounds=0;first=[None]*len(x)
 while not all(first):
  _,out,accepted,states,graph=a.run(runner,b,states);rounds+=1
  assert graph and all(s is None for s in states) and runner.calls==rounds*k
  assert torch.equal(torch.tensor(out),b.input_ids.view(-1,8))
  for i,ok in enumerate(accepted):
   if ok:
    assert runner.kv[i].tolist()==out[i] and ok==8
    if first[i] is None:first[i]=rounds
  assert rounds<=9
 return out,runner.kv,first
ncase=0
for n,t,i in itertools.product([1,7,64],[.9,1.],range(6)):
 x=torch.zeros(n,8,dtype=torch.long);pm=torch.arange(8)[None,:] < ((torch.arange(n)+i)%9)[:,None];x[pm]=torch.randint(0,4,(int(pm.sum()),))
 ref,kv,tick=simulate(x,1,t,pm)
 for k in [2,3,4,6,9]:
  out,cache,rounds=simulate(x,k,t,pm);assert ref==out and torch.equal(kv,cache) and rounds==[(j+k-1)//k for j in tick];ncase+=1
print('PASS',ncase,'real SGLang FDFO flow with simulated forward and KV: tokens, committed rows, final state')
