"""Optional OpenPangu segmented vision attention, preserving image and window boundaries."""
import torch
import torch.nn.functional as F


def layout(offsets, tokens, device):
    ends = [0]
    for x in offsets:
        if x < ends[-1] or x > tokens:
            raise ValueError('Out-of-range or descending boundary')
        if x != ends[-1]:
            ends.append(x)
    if not offsets or offsets[0] != 0 or ends[-1] != tokens or tokens <= 0:
        raise ValueError('Incomplete vision layout')
    longest = max(b-a for a,b in zip(ends, ends[1:]))
    return torch.tensor(ends, dtype=torch.int32, device=device), longest


def attention(q, k, v, spec, scale):
    cu, span = spec
    if q.device.type == 'cpu':
        bounds = cu.tolist()
        return torch.cat([F.scaled_dot_product_attention(
            q[a:b].transpose(0,1), k[a:b].transpose(0,1), v[a:b].transpose(0,1),
            dropout_p=0.,scale=scale).transpose(0,1) for a,b in zip(bounds,bounds[1:])])
    from torch.nn.attention.varlen import varlen_attn
    if q.dtype != torch.bfloat16 or q.shape != k.shape or q.shape != v.shape:
        raise RuntimeError('Expected equal-shaped BF16 vision Q/K/V')
    return varlen_attn(q,k,v,cu,cu,span,span,scale=scale)
