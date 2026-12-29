import itertools,os,sys,torch
from pathlib import Path
from types import SimpleNamespace as NS
from sglang.srt.dllm.algorithm import low_confidence as lc
from sglang.srt.dllm import dvl_tick as tick
from sglang.srt.model_executor.runner import decode_cuda_graph_runner as gr
for mod in [lc,tick,gr]:assert Path(mod.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve())
torch.manual_seed(823);torch.set_num_threads(1)
class FullCudaGraphBackend:
 def replay(self,key,fb):
  x=r.buffers.input_ids.view(-1,8);self.kv=x.clone()
  z=scores(x);tick.capture_tail(r,NS(input_ids=x.flatten()),NS(full_logits=z),len(x));return z
class Runner:
 def forward(self,fb,pp_proxy_tensors):
  if os.environ['DVLM_TICK']=='1':
   r.buffers.input_ids[:n*8].copy_(fb.input_ids);r.raw_num_token=n*8
   z=tick.replay(r,fb);self.kv=r.backend.kv[:n]
  else:
   self.kv=fb.input_ids.view(-1,8).clone();z=scores(self.kv)
  return NS(can_run_graph=True,logits_output=NS(full_logits=z))
def scores(x):
 idx=(x.sum(1,keepdim=True)+torch.arange(8))%43+1
 z=torch.zeros(len(x),8,48,dtype=dt);z.scatter_(2,idx[:,:,None],torch.where(idx%3==0,12.,3.)[:,:,None].to(dt));return z.flatten(0,1)
num=0
for k,t in [(2,.9),(3,.9),(9,1.)]:
 os.environ.update(DVLM_FDFO_STEPS=str(k),DVLM_TICK='1')
 cfg=NS(mask_id=0,first_done_first_out_mode=True,block_size=8,algorithm_config={'threshold':t},confirm_fuse=False,requires_separate_context_encoding=False)
 a=lc.Algorithm(cfg);r=NS(dllm_config=cfg,max_bs=128,device='cpu',pp_size=1,backend=FullCudaGraphBackend(),_replay_graph_key=0,buffers=NS(input_ids=torch.zeros(128*8,dtype=torch.long)))
 tick.initialize(r)
 for n,j,dt in itertools.product((1,7,17,63,127,128), range(10),(torch.float32,torch.bfloat16)):
  x=torch.zeros(n,8,dtype=torch.long);pm=torch.arange(8)[None,:]<((torch.arange(n)+j)%9)[:,None] if j<9 else None
  if pm is not None:x[pm]=torch.randint(0,4,(int(pm.sum()),))
  for count in range(10):
   def run(flag):
    os.environ['DVLM_TICK']=flag;runner=Runner();fb=NS(batch_size=n,input_ids=x.flatten().clone(),dllm_prompt_mask=pm,forward_mode=NS(is_dllm_extend=lambda:True))
    _,out,ok,states,graph=a.run(runner,fb,None);assert graph and all(s is None for s in states)
    return out,ok,runner.kv
   ref,ok,kv=run('0');out,acc,z=run('1');assert ref==out and ok==acc and torch.equal(kv,z)
   assert all(not done or z[i].tolist()==out[i] for i,done in enumerate(acc))
   if all(ok):break
   x=torch.tensor(out).flip(0);pm=pm.flip(0) if pm is not None else None
  else:raise AssertionError('no progress')
  num+=1
print('PASS',num,'tick vs original, padded slots, reordered rows, literal prompts, ties, and final KV')
