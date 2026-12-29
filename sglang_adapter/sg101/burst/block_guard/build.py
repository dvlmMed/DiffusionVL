"""从已安装的 sg101 生成同时包含 burst 与完整块保护的全新覆盖目录。"""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REL = Path('sglang/srt/managers/scheduler_components/prefill_admission.py')
BASE = '158e838f30568d27685904fb823c19da89c7e12806867a07dddd074e8f67f00b'
NEW = 'bb7e2016577a88cc247fc3ee5526092242958777f5034514897c45b5664903cd'


def build(src, dst):
    src = src.resolve(strict=True)
    if dst.exists() or dst.is_symlink() or dst.resolve().is_relative_to(src):
        raise ValueError('必须使用安装目录外的新路径')
    if hashlib.sha256((src.parent / REL).read_bytes()).hexdigest() != BASE:
        raise ValueError('调度源码与验证版本不同')
    # 复用原构建器，在临时目录合并清单，保持原始 burst 补丁与共享安装不变。
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        manifest = json.loads((HERE.parent / 'manifest.json').read_bytes())
        burst = (HERE.parent / 'burst.patch').read_bytes()
        if hashlib.sha256(burst).hexdigest() != manifest['patch_sha256']:
            raise ValueError('burst 补丁校验失败')
        combined = burst + (HERE / 'guard.patch').read_bytes()
        manifest['files'][str(REL)] = {'base': BASE, 'new': NEW}
        manifest['patch_sha256'] = hashlib.sha256(combined).hexdigest()
        (root / 'manifest.json').write_text(json.dumps(manifest))
        (root / 'burst.patch').write_bytes(combined)
        (root / 'overlay.py').write_bytes((HERE.parent / 'overlay.py').read_bytes())
        subprocess.run([sys.executable, '-B', str(root / 'overlay.py'), str(src), str(dst)], check=True)


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit('build.py SGLANG_DIR NEW_OVERLAY_DIR')
    build(Path(sys.argv[1]), Path(sys.argv[2]))
