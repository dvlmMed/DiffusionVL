import os,sys,itertools,torch
from pathlib import Path
from types import SimpleNamespace as NS
import sglang.srt.dllm.algorithm.low_confidence as alg
assert Path(alg.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve())
torch.set_num_threads(1);torch.manual_seed(2026)
class Runner:
 def __init__(self):self.model=self;self._op_sparse=True;self.calls=[];self.project=0
 def forward(self,b,pp_proxy_tensors):
  x=b.input_ids.view(-1,8);self.calls.append(x.clone());idx=(x.sum(1,keepdim=True)+torch.arange(8))%30+1
  z=torch.zeros(len(x),8,32);z.scatter_(2,idx[...,None],torch.where(idx%3==0,13.,3.)[...,None]);z=z.flatten(0,1)
  return NS(logits_output=NS(full_logits=z,hidden_states=z),can_run_graph=True)
 def op_project(self,h):self.project+=len(h);return h
nc=0
for k,t,n,j in itertools.product((2,3,6,9),(.8,.9,1.),(1,8,17,128),range(9)):
 os.environ['DVLM_FDFO_STEPS']=str(k)
 a=alg.Algorithm(NS(block_size=8,mask_id=0,first_done_first_out_mode=True,algorithm_config={'threshold':t}))
 x=torch.zeros(n,8,dtype=torch.int32);pm=torch.arange(8)<((torch.arange(n)+j)%9)[:,None];x[pm]=torch.randint(0,3,(int(pm.sum()),),dtype=x.dtype);st=None
 for tick in range(6):
  def run(flag,states):
   os.environ['DVLM_OP_PACK']=flag;r=Runner();b=NS(batch_size=len(x),input_ids=x.flatten().clone(),dllm_prompt_mask=pm,forward_mode=NS(is_dllm_extend=lambda:True));_,ids,ok,state,_=a.run(r,b,states);return ids,ok,state,r
  ids,ok,_,ref=run('0',None);new,ac,counts,cand=run('1',st);assert (ids,ok)==(new,ac)
  assert all(torch.equal(i,j) for i,j in zip(ref.calls,cand.calls));assert cand.project<=k*len(x)*8
  assert all(not v or cand.calls[-1][idx].tolist()==ids[idx] for idx,v in enumerate(ac))
  keep=[idx for idx,v in enumerate(ac) if not v][::-1]
  if not keep:break
  x=torch.tensor(ids,dtype=x.dtype)[keep];pm=pm[keep];st=[counts[i] for i in keep]
 else:raise AssertionError('never finished')
 nc+=1
x=torch.zeros(16,8,dtype=torch.long);pm=None
try:run('1',[0]*16)
except RuntimeError as e:assert 'budget' in str(e)
else:raise AssertionError('bad budget accepted')
print('PASS',nc,'packed batches including reorder, partial blocks, literal prompts, invalid budget and final KV')
