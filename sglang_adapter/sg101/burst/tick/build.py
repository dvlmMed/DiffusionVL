"""Construct a fresh tick overlay. Unedited files remain read-only dependencies."""
import hashlib, shutil, subprocess, sys
from pathlib import Path
here=Path(__file__).resolve().parent
src=Path(sys.argv[1]).resolve(strict=True)
dst=Path(sys.argv[2]).resolve()
if not __debug__ or dst.exists() or dst.is_relative_to(src):raise ValueError(dst)
g=Path('srt/model_executor/runner/decode_cuda_graph_runner.py')
if hashlib.sha256((src/g).read_bytes()).hexdigest()!='ce2d9e2741c7b45c04b254e923c2ff3ad34bcf1065c8537dd1b2d27c369d54b7':raise ValueError('Unknown runner')
subprocess.run([sys.executable,'-B',here.parent/'overlay.py',src,dst],check=True)
pkg=dst/'sglang'
# Expand exactly one symlink created by overlay.py (never edit its target).
link=pkg/'srt/model_executor'
assert link.is_symlink() and link.resolve()==src/'srt/model_executor' and link.parent.resolve().is_relative_to(dst)
link.unlink()
for folder in [g.parent.parent,g.parent]:
 p=pkg/folder;p.mkdir()
 for f in (src/folder).iterdir():
  if f.name!='__pycache__' and f not in (src/g.parent,src/g): (p/f.name).symlink_to(f)
def generate(file,subs):
 dest=pkg/file
 assert not dest.is_symlink() and dest.resolve().is_relative_to(dst)
 t=(dest if dest.exists() else src/file).read_text()
 for a,b in subs:
  assert t.count(a)==1,a
  t=t.replace(a,b)
 compile(t,str(dest),'exec');dest.write_text(t)
generate(g,[('import contextlib\n','import contextlib\nfrom sglang.srt.dllm import dvl_tick\n'),('        self.buffers.share_buffers(exclude=self._private_input_slots())','        self.buffers.share_buffers(exclude=self._private_input_slots())\n        dvl_tick.initialize(self)'),('                    self._run_capture_tail_hooks(out, forward_batch, num_tokens)','                    self._run_capture_tail_hooks(out, forward_batch, num_tokens)\n                    dvl_tick.capture_tail(self, forward_batch, out, bs)'),('output = self.backend.replay(self._replay_graph_key, forward_batch)','output = dvl_tick.replay(self, forward_batch)')])
generate('srt/dllm/algorithm/low_confidence.py', [('            return self._burst_fdfo(model_runner, forward_batch)','''            if os.environ.get('DVLM_TICK') == '1':
                from sglang.srt.dllm.dvl_tick import dispatch
                return dispatch(self, model_runner, forward_batch)
            return self._burst_fdfo(model_runner, forward_batch)''')])
with (pkg/'srt/dllm/dvl_tick.py').open('xb') as f:f.write((here/'tick.py').read_bytes())
