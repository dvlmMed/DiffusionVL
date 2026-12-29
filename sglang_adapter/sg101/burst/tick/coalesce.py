"""One experimental scheduler variant for packed OpenPangu with segmented vision."""
from pathlib import Path as P
import sys, subprocess, hashlib
here=P(__file__).resolve().parent
root=P(sys.argv[1]).resolve(strict=True)
subprocess.run([sys.executable,'-B',here.parent/'openpangu_head/build.py',sys.argv[2],root/'group'],check=True)
p=root/'group/lib_pack/sglang/srt/dllm/mixin/scheduler.py'
if p.is_symlink() or not p.resolve().is_relative_to(root) or hashlib.sha256(p.read_bytes()).hexdigest()!='678baaeba0b80384d2aef16a387736459a46d5648624c72968312003d92d1e2b':raise ValueError(p)
s=p.read_text()
assert s.count('0 < len(prefill_reqs) < 4:')==1
s=s.replace('0 < len(prefill_reqs) < 4:', '0 < len(prefill_reqs) < 8:')
compile(s,str(p),'exec')
p.write_text(s)
t=(here.parent/'test_policy.py').read_text().replace("'lib/sglang/", "'group/lib_pack/sglang/").replace('[0,1,2,3,4,17]', '[0,1,2,3,4,5,6,7,8,9,17]').replace('0<pref<4','0<pref<8')
with (root/'test_group.py').open('x') as f:f.write(t)
subprocess.run([sys.executable,'-B','test_group.py'],cwd=root,check=True)
