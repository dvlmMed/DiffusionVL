from pathlib import Path
from types import SimpleNamespace as NS
import itertools,os,sys,torch
import sglang.srt.dllm.algorithm.low_confidence as alg
assert Path(alg.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve())
torch.set_num_threads(1);torch.manual_seed(7)
class Runner:
 def __init__(self,z):self.z=z;self.model=self;self._op_sparse=True;self.calls=[];self.sizes=[]
 def forward(self,b,pp_proxy_tensors):
  idx=len(self.calls);self.calls.append(b.input_ids.clone());x=self.z[idx].flatten(0,1)
  return NS(logits_output=NS(full_logits=x,hidden_states=x),can_run_graph=True)
 def op_project(self,h):self.sizes.append(len(h));return h
os.environ['DVLM_FDFO_STEPS']='9';count=0
for threshold,n,j,mode in itertools.product((.9,1.),(1,7,64,128),range(9),('normal','many','tie')):
 ids=torch.zeros(n,8,dtype=torch.int32 if j%2 else torch.long);pm=torch.arange(8)<((torch.arange(n)+j)%9)[:,None];ids[pm]=torch.randint(0,20,(int(pm.sum()),),dtype=ids.dtype)
 if j==0:pm=None
 z=torch.randn(9,n,8,31)
 if mode=='many':z[...,4]+=torch.randint(0,2,(9,n,8))*14
 if mode=='tie':z.zero_();z[...,1:3]=4
 z[...,0]=-torch.inf
 a=alg.Algorithm(NS(block_size=8,mask_id=0,first_done_first_out_mode=True,algorithm_config={'threshold':threshold}))
 def run(flag):
  os.environ['DVLM_OP_HEAD9']=flag;r=Runner(z);b=NS(batch_size=n,input_ids=ids.flatten().clone(),dllm_prompt_mask=pm,forward_mode=NS(is_dllm_extend=lambda:True));ptr=b.input_ids.data_ptr();a._op_log=True
  _,out,accepted,states,graph=a.run(r,b,None);assert ptr==b.input_ids.data_ptr() and accepted==[8]*n and graph and states==[None]*n and out==r.calls[-1].view(n,8).tolist()
  return out,r
 ref,x=run('0');new,y=run('1');assert new==ref and len(y.calls)==9 and y.sizes==[n*k for k in range(8,0,-1)]
 assert all(torch.equal(old,new) for old,new in zip(x.calls,y.calls,strict=True));count+=1
ids.zero_();pm=None;z[...,0]=100
try:run('1')
except RuntimeError as exc:assert 'generated mask' in str(exc)
else:raise AssertionError('generated mask accepted')
print('PASS',count,'paired batches with every intermediate, KV, projection counts and literal-mask guard')
