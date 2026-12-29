"""Build both optional OpenPangu heads in a fresh directory on top of sg101 burst."""
from pathlib import Path
import argparse, hashlib, json, shutil, subprocess, sys

HERE = Path(__file__).resolve().parent
MANIFEST = json.loads((HERE / 'manifest.json').read_text())

def verify(file, expected):
    if file.is_symlink() or not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != expected:
        raise ValueError(f'Unexpected input or digest: {file}')

def build(source, destination):
    source = source.resolve(strict=True)
    root = destination.resolve()
    adapter = HERE.parents[2]
    if root.is_relative_to(source) or root.is_relative_to(adapter):
        raise ValueError('Choose a separate output folder outside of both source trees')
    destination.mkdir(mode=0o700, exist_ok=False)
    for variant in ('op', 'lib_head', 'lib_pack'):
        path, old, new, patch_hash = MANIFEST[variant]
        target = root / variant
        patch = HERE / (variant + '.patch')
        verify(patch, patch_hash)
        if variant == 'op':
            package = target / 'sglang_adapter'
            package.mkdir(mode=0o700, parents=True)
            for py in adapter.glob('*.py'):
                shutil.copyfile(py, package / py.name)
        else:
            subprocess.run([sys.executable, '-B', HERE.parent / 'overlay.py', source, target], check=True)
        file = target / path
        if not file.resolve().is_relative_to(target):
            raise ValueError(file)
        verify(file, old)
        subprocess.run(['patch', '--batch', '--fuzz=0', '-p1', '-i', patch], cwd=target, check=True)
        verify(file, new)
    print('Verified private overlays:', root)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('sglang', type=Path)
    ap.add_argument('destination', type=Path)
    args = ap.parse_args()
    build(args.sglang, args.destination)
