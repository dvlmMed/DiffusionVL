"""Instrument only a fresh, private burst overlay. Events read after existing D2H."""
from pathlib import Path
import subprocess,sys
root=Path(sys.argv[2]).absolute()
subprocess.run([sys.executable,'-B',Path(__file__).resolve().parents[1]/'overlay.py',sys.argv[1],root],check=True)
def file(name):
 p=root/'sglang/srt/dllm'/name
 assert not p.is_symlink() and p.resolve().is_relative_to(root.resolve())
 return p
p=file('algorithm/low_confidence.py');t=p.read_text()
def sub(s,a,b):
 assert s.count(a)==1,a
 return s.replace(a,b)
t=sub(t,'import os\n','''import os
import time as _timer

def _mark():
    e = torch.cuda.Event(enable_timing=True)
    e.record()
    return e
''')
t=sub(t,'            self._attach_canvas_mask(model_runner, forward_batch)\n            out = model_runner.forward(forward_batch, pp_proxy_tensors=None)\n            return out.logits_output, None, None, algo_states, out.can_run_graph','''            start = _mark()
            self._attach_canvas_mask(model_runner, forward_batch)
            out = model_runner.forward(forward_batch, pp_proxy_tensors=None)
            if not hasattr(self, '_canvas_times'):
                self._canvas_times = []
            self._canvas_times.append((start, _mark()))
            return out.logits_output, None, None, algo_states, out.can_run_graph''')
a,b=t.split('    def _burst_fdfo(');b,c=b.split('    def _mask_index(')
b=sub(b,'        for i in range(self._dvl_steps):','''        events = [_mark()]
        for i in range(self._dvl_steps):''')
b=sub(b,'            logits = out.logits_output.full_logits','''            events.append(_mark())
            logits = out.logits_output.full_logits''')
b=sub(b,'            if i + 1 < self._dvl_steps:', '''            events.append(_mark())
            if i + 1 < self._dvl_steps:''')
b=sub(b,'        packed = torch.cat','        host = _timer.perf_counter()\n        packed = torch.cat')
b=sub(b,'        accepted = [width if row.pop() else 0 for row in packed]', '''        wait = (_timer.perf_counter() - host) * 1000
        accepted = [width if row.pop() else 0 for row in packed]
        canvas = getattr(self, '_canvas_times', [])
        assert events[-1].query() and all(end.query() for _,end in canvas)
        dt = [a.elapsed_time(b) for a,b in zip(events,events[1:])]
        print('TICKMS', n, self._dvl_steps, len(canvas), sum(a.elapsed_time(b) for a,b in canvas),
              sum(dt[::2]), sum(dt[1::2]), wait, int(out.can_run_graph), flush=True)
        self._canvas_times = []''')
t=a+'    def _burst_fdfo('+b+'    def _mask_index('+c
compile(t,str(p),'exec');p.write_text(t)
p=file('mixin/scheduler.py');t=p.read_text()+'''
import time as _tm
def _timed(method, label):
    def call(*args, **kw):
        start = _tm.perf_counter()
        result = method(*args, **kw)
        if label == 'POSTMS' or result is not None:
            print(label, (_tm.perf_counter()-start)*1000, flush=True)
        return result
    return call
for _name,_label in [('get_new_batch_dllm','PLANMS'), ('process_batch_result_dllm','POSTMS')]:
    setattr(SchedulerDllmMixin,_name,_timed(getattr(SchedulerDllmMixin,_name),_label))
'''
compile(t,str(p),'exec');p.write_text(t)
