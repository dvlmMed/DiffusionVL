import torch,importlib.util,sys
from pathlib import Path
from types import SimpleNamespace as NS
from sglang_adapter import openpangu_vision as cand, dvl_vision as attn
src=Path(__file__).resolve().parents[3]/'openpangu_vision.py'
spec=importlib.util.spec_from_file_location('dvl_ref',src);ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
torch.manual_seed(241);torch.set_num_threads(1)
if __name__=='__main__':
 with torch.inference_mode():
  if sys.argv[1]=='cpu':
   cfg=NS(spatial_merge_size=2,patch_size=2,temporal_patch_size=2,in_channels=3,hidden_size=32,num_heads=2,depth=4,intermediate_size=60,window_size=16,fullatt_block_indexes=[1,3],out_hidden_size=24)
   a,b=[m.OpenPanguVisionTransformer(cfg).eval() for m in (ref,cand)];b.load_state_dict(a.state_dict())
   for t in (1,2):
    for h in (2,6,8,10,16):
     for w in (4,8,14):
      grid=torch.tensor([[t,h,w],[1,6,12]]);x=torch.randn(t*h*w+72,12)
      torch.testing.assert_close(a(x,grid),b(x,grid),atol=2e-6,rtol=1e-5)
   for z in ([0,1,5],[1,3],[0,2,1,3],[0,1]):
    try:attn.layout(z,3,'cpu')
    except ValueError:pass
    else:raise AssertionError(z)
   print('PASS 30 CPU vision towers and 4 invalid layouts')
  else:
   assert sys.argv[1]=='cuda' and torch.cuda.device_count()==1
   for ends in ([0,256,256,448,576,640],[0,1088,1664],[0,4,12,16,20,276]):
    n=ends[-1];z=torch.randn(n,3,16,96,device='cuda',dtype=torch.bfloat16);q,k,v=z.unbind(1);mask=ref.OpenPanguVisionTransformer._segment_mask(torch.tensor(ends),n,'cuda')
    a=torch.nn.functional.scaled_dot_product_attention(q.transpose(0,1),k.transpose(0,1),v.transpose(0,1),attn_mask=mask,scale=96**-.5).transpose(0,1)
    b=attn.attention(q,k,v,attn.layout(ends,n,'cuda'),96**-.5)
    print(n,(a-b).abs().max().item(),(a-b).float().abs().mean().item());torch.testing.assert_close(a,b,atol=.032,rtol=.02)
   print('PASS 3 CUDA segment checks')
