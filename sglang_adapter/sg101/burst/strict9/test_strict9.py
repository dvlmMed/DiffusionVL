"""Exercise actual Algorithm.run with simulated model and compare every KV input to HF's rule."""
from pathlib import Path
from types import SimpleNamespace as NS
import os, itertools, sys, torch
import sglang.srt.dllm.algorithm.low_confidence as alg
assert Path(alg.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve())
torch.set_num_threads(1)
class Runner:
    def __init__(self, logits):self.logits=logits;self.calls=[]
    def forward(self,batch,pp_proxy_tensors):
        self.calls.append(batch.input_ids.view(-1,8).clone())
        logit=self.logits[len(self.calls)-1]
        return NS(logits_output=NS(full_logits=logit.flatten(0,1)),can_run_graph=True)
def algorithm(k=9,t=1.):
    os.environ['DVLM_FDFO_STEPS']=str(k)
    return alg.Algorithm(NS(block_size=8,mask_id=0,first_done_first_out_mode=True,algorithm_config={'threshold':t}))
def batch(x,pm):
    return NS(batch_size=len(x),input_ids=x.flatten().clone(),dllm_prompt_mask=pm,forward_mode=NS(is_dllm_extend=lambda:True))
def oracle(ids,pending,z):
    x=z.float().argmax(-1)
    p=z.float().softmax(-1).gather(-1,x[...,None]).squeeze(-1)
    sel=p.masked_fill(~pending,-torch.inf).argmax(1)
    fill=pending & (torch.arange(8)==sel[:,None])
    return torch.where(fill,x,ids).to(ids.dtype),pending & ~fill
os.environ['DVLM_STRICT9']='1';torch.manual_seed(42);cases=hits=0
for n,dtype,kind,i in itertools.product([1,7,64,128,192],[torch.bfloat16,torch.float32],['random','tie','literal','no-mask-token'],range(9)):
    x=torch.zeros(n,8,dtype=torch.int32 if i%2 else torch.long)
    pm=torch.arange(8)<((torch.arange(n)+i)%9)[:,None];x[pm]=torch.randint(0,4,(int(pm.sum()),),dtype=x.dtype)
    if i==0:pm=None
    pending=x==0 if pm is None else (x==0)&~pm
    z=torch.randn(9,n,8,33).to(dtype)
    if kind=='tie':z.fill_(0);z[...,3:5]=3
    if kind=='literal':z[...,0]=20
    if kind=='no-mask-token':z[...,0]=-torch.inf
    runner=Runner(z);b=batch(x,pm);ptr=b.input_ids.data_ptr();out,ids,accepted,states,graph=algorithm().run(runner,b,None)
    assert len(runner.calls)==9 and b.input_ids.data_ptr()==ptr and graph and states==[None]*n
    old=x.clone()
    for j in range(8):
        assert torch.equal(runner.calls[j],old),(i,j,kind)
        old,pending=oracle(old,pending,z[j])
    assert not pending.any() and torch.equal(runner.calls[8],old) and ids==old.tolist() and accepted==[8]*n
    assert torch.equal(b.input_ids,old.flatten());cases+=1;hits+=n
    if kind=='no-mask-token' and dtype==torch.float32:
        os.environ['DVLM_STRICT9']='0';base=Runner(z);assert algorithm().run(base,batch(x,pm),None)[1:3]==(ids,accepted)
        assert all(torch.equal(a,b) for a,b in zip(base.calls,runner.calls,strict=True));os.environ['DVLM_STRICT9']='1'
for k,t in [(9,.9),(3,1.),(2,1.),(6,1.)]:
    a=algorithm(k,t);a._strict9_fdfo=lambda *_:(_ for _ in ()).throw(AssertionError())
    runner=Runner(z);a.run(runner,batch(x,pm),None);assert len(runner.calls)==k
print('PASS strict9',cases,'batches',hits,'rows, every input and final KV; four fallback paths')
