"""Build burst, then patch just its private low_confidence.py copy."""
import hashlib,json,subprocess,sys
from pathlib import Path
here=Path(__file__).resolve().parent
info=json.loads((here/'manifest.json').read_text())
patch=here/'strict9.patch'
def verify(p,digest):
    if not p.is_file() or p.is_symlink() or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:
        raise ValueError('unexpected file: '+str(p))
if __name__=='__main__':
    source,target=map(Path,sys.argv[1:])
    verify(patch,info['patch'])
    if target.exists() or target.is_symlink():raise FileExistsError(target)
    subprocess.run([sys.executable,'-B',str(here.parent/'overlay.py'),source,target],check=True)
    dest=target/info['file']
    if not dest.resolve().is_relative_to(target.resolve()):raise ValueError(dest)
    verify(dest,info['base'])
    subprocess.run(['patch','--batch','--fuzz=0','-p1','-i',str(patch)],cwd=target,check=True)
    verify(dest,info['new'])
