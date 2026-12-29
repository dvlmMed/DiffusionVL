"""Combine audited OpenPangu pack overlay and private vision module; never edit linked files."""
import sys,subprocess,shutil,hashlib,json
from pathlib import Path as P
h=P(__file__).resolve().parent
src=P(sys.argv[1]).resolve(strict=True);root=P(sys.argv[2]).resolve()
if root.exists() or root.is_relative_to(src) or root.is_relative_to(h.parents[2]):raise ValueError(root)
subprocess.run([sys.executable,'-B',h.parent/'openpangu_head/build.py',src,root],check=True)
subprocess.run([sys.executable,'-B',h/'build_vision.py',root/'vision'],check=True)
pkg=root/'vision/sglang_adapter';target=pkg/'openpangu_vl.py';source=root/'op/sglang_adapter/openpangu_vl.py'
_,a,b,_=json.loads((h.parent/'openpangu_head/manifest.json').read_text())['op']
for f,s in [(target,a),(source,b)]:
 if f.is_symlink() or not f.resolve().is_relative_to(root) or hashlib.sha256(f.read_bytes()).hexdigest()!=s:raise ValueError(f)
shutil.copyfile(source,target)
