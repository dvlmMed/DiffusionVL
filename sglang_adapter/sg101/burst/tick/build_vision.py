import hashlib,sys,shutil
from pathlib import Path
here=Path(__file__).resolve().parent
base=here.parents[2]
out=Path(sys.argv[1]).resolve()
if out.exists() or out.is_relative_to(base):raise ValueError(out)
source=base/'openpangu_vision.py'
if hashlib.sha256(source.read_bytes()).hexdigest()!='abb3575534c21984b8a845069eaee310deff138d54bae218f54d71b57d0eb6b4':raise ValueError(source)
t=source.read_text().replace('from torch import nn','from torch import nn\nfrom . import dvl_vision')
a=t.index('        # (S, H, D)');b=t.index('\n\nclass OpenPanguVLMLP',a)
t=t[:a]+'''        out = dvl_vision.attention(q, k, v, mask, self.scaling)
        return self.proj(out.reshape(seq_length, -1).contiguous())
'''+t[b:]
a=t.index('        cu_window_seqlens = torch.tensor(');b=t.index('        seq_len, _ = hidden_states.size()',a);t=t[:a]+t[b:]
a=t.index('        cu_seqlens = torch.repeat_interleave(');b=t.index('        intermediates = []',a)
t=t[:a]+'''        ends = [0]
        for frames, h, w in grid_thw.tolist():
            for _ in range(frames):
                ends.append(ends[-1] + h*w)
        cu_seqlens = dvl_vision.layout(ends, seq_len, hidden_states.device)
        cu_window_seqlens = dvl_vision.layout(cu_window_seqlens, seq_len, hidden_states.device)
        if not getattr(self, '_dvl_logged', False):
            print('DVLM_VISION_VARLEN', seq_len, cu_seqlens[1], cu_window_seqlens[1], flush=True)
            self._dvl_logged = True

'''+t[b:]
t=t.replace('blk(hidden_states, mask_for(bounds), position_embeddings)','blk(hidden_states, bounds, position_embeddings)')
compile(t,str(source),'exec');out.mkdir(mode=0o700);pkg=out/'sglang_adapter';pkg.mkdir()
for f in base.glob('*.py'):
 if f!=source:shutil.copyfile(f,pkg/f.name)
(pkg/source.name).write_text(t);shutil.copyfile(here/'vision.py',pkg/'dvl_vision.py')
