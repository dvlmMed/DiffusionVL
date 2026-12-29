"""Build a private import overlay; never patch the installed SGLang tree."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
PATCH = HERE / 'sglang-1.0.1-dvlm.patch'
MANIFEST = json.loads((HERE / 'manifest.json').read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def build(source, target):
    source = source.resolve(strict=True)
    if source.name != 'sglang' or not (source / '__init__.py').is_file():
        raise ValueError('expected site-packages/sglang')
    if digest(PATCH) != MANIFEST['patch_sha256']:
        raise ValueError('patch digest mismatch')
    files = {Path(name): info for name, info in MANIFEST['files'].items()}
    for name in files:
        if name.is_absolute() or name.parts[0] != 'sglang' or '..' in name.parts:
            raise ValueError(name)
    observed = {name: digest(source.parent / name) for name in files}
    if all(observed[n] == v['new'] for n, v in files.items()):
        print('Already patched:', source.parent)
        return
    for name, info in files.items():
        if observed[name] != info['base']:
            raise ValueError(f'unrecognized source, refusing to patch: {name}')
    if target.resolve().is_relative_to(source):
        raise ValueError('target must be outside sglang')
    target.mkdir(mode=0o700, exist_ok=False)
    for name, info in files.items():
        dst = target / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if info['base']:
            dst.write_bytes((source.parent / name).read_bytes())
    subprocess.run(['patch', '-p1', '--batch', '--fuzz=0', '-i', str(PATCH)],
                   cwd=target, check=True)
    for name, info in files.items():
        if digest(target / name) != info['new']:
            raise ValueError(f'overlay mismatch: {name}')
    parents = {p for name in files for p in name.parents if p != Path('.')}
    for parent in parents:
        for original in (source.parent / parent).iterdir():
            dst = target / parent / original.name
            if original.name != '__pycache__' and not dst.exists():
                dst.symlink_to(original)
    print('Prepend to PYTHONPATH:', target.resolve())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='site-packages/sglang')
    parser.add_argument('target', type=Path, help='nonexistent output directory')
    args = parser.parse_args()
    build(args.source, args.target)
