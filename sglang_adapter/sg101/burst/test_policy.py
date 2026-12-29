from pathlib import Path
from types import SimpleNamespace as NS
from itertools import product
import ast
f=Path('lib/sglang/srt/dllm/mixin/scheduler.py');tree=ast.parse(f.read_text());fn=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='_process_dllm_batches')
phase=NS(STAGING_DECODE='sd',INCOMING_DECODE='id',INCOMING_PREFILL='ip',STAGING_PREFILL='sp');ctx=dict(DllmReqPhase=phase,ForwardMode=NS(DLLM_EXTEND='e',EXTEND='x'))
exec('from __future__ import annotations\n'+ast.unparse(fn),ctx);run=ctx[fn.name]
count=0
for limit,pref,dec,staged in product(range(5),[0,1,2,3,4,17],[0,1,31,32,60],(0,1)):
 ps=[NS(dllm_phase='sp' if i==0 and staged else 'ip') for i in range(pref)];ds=[NS(dllm_phase='sd') for _ in range(dec)]
 manager=NS(get_prefill_requests=lambda:ps,get_decode_requests=lambda:ds)
 def process(a,items,*args,**k):a.can_run_list.extend(items)
 stub=NS(_dvl_defer_limit=limit,_dvl_delay=0,dllm_manager=manager,dllm_config=NS(requires_separate_context_encoding=False),_process_batch_by_phase=process)
 cap=limit if dec>=32 and 0<pref<4 and not staged else 0
 for i in range(2*(limit+1)):
  ad=NS(can_run_list=[]);run(stub,ad,None)
  assert ad.can_run_list==(ps if ps and i%(cap+1)==cap else ds)
  assert 0<=stub._dvl_delay<=limit
  count+=1
print('PASS',count,'scheduler checks: bounded wait, no staged prefill deferral, low load and empty queues')
