"""Generate a self-contained HTML report on why the linear-attention layers
cannot be trained with the BD3-LM block-diffusion mask.

All mask figures are computed from the repository's real `block_diff_mask` and
from the inference mask built inside `generate_with_bd3lm`, then emitted as
inline SVG so the report needs no external assets.
"""

import argparse
import html
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "train"))
from llava.model.language_model.bd3lm_utils import block_diff_mask

N = 12
BLOCK = 4

# Scale used for the chunkwise-decomposition figure (4 chunks reads better there).
CHUNK_N = 16
CHUNK_B = 4

# Realistic training shape, used for the sequential-depth comparison.
REAL_N = 8192
REAL_CHUNK = 64

C_ON = "#2f6fb3"
C_OFF = "#eef0f2"
C_SHARED = "#a8c8e6"
C_FULL_ONLY = "#d1495b"
C_LIN_ONLY = "#e9c46a"
C_BD = "#2f6fb3"
C_OBC = "#e07a5f"
C_BC = "#81b29a"
C_GRID = "#b9bfc6"
C_SPLIT = "#c1121f"
C_INTRA = "#2f6fb3"
C_INTER = "#c8a24a"
C_SEQ = "#d1495b"


def training_full_mask(n=N, block=BLOCK):
    q = torch.arange(n * 2)[:, None]
    kv = torch.arange(n * 2)[None, :]
    return block_diff_mask(b=None, h=None, q_idx=q, kv_idx=kv, block_size=block, n=n)


def training_mask_components(n=N, block=BLOCK):
    """Re-derive the three sub-masks so the figure can colour them separately."""
    q_idx = torch.arange(n * 2)[:, None]
    kv_idx = torch.arange(n * 2)[None, :]
    x0_q = q_idx >= n
    x0_kv = kv_idx >= n
    block_q = torch.where(x0_q, (q_idx - n) // block, q_idx // block)
    block_kv = torch.where(x0_kv, (kv_idx - n) // block, kv_idx // block)

    block_diagonal = (block_q == block_kv) & (x0_q == x0_kv)
    offset_block_causal = (block_q > block_kv) & x0_kv & ~x0_q
    block_causal = (block_q >= block_kv) & x0_kv & x0_q

    combined = block_diagonal | offset_block_causal | block_causal
    assert torch.equal(combined, training_full_mask(n, block)), "component re-derivation drifted"
    return block_diagonal, offset_block_causal, block_causal


def causal_visibility(size):
    q = torch.arange(size)[:, None]
    kv = torch.arange(size)[None, :]
    return kv <= q


def inference_full_mask(n=N, block=BLOCK):
    num_blocks = n // block
    m = torch.tril(torch.ones(num_blocks, num_blocks))
    return m.repeat_interleave(block, 0).repeat_interleave(block, 1).bool()


def chunk_decomposition_masks(n=CHUNK_N, block=CHUNK_B):
    """Split the causal field into the part a chunk computes exactly and the part
    that survives only as a compressed running state."""
    q = torch.arange(n)[:, None]
    kv = torch.arange(n)[None, :]
    causal = kv <= q
    same_chunk = (q // block) == (kv // block)
    return causal & same_chunk, causal & ~same_chunk


def svg_depth_bars(n=REAL_N, block=REAL_CHUNK, width=560):
    """Sequential-depth comparison: n steps versus n/block + (block-1)."""
    scan, solve = n // block, block - 1
    total = scan + solve
    rows = [
        ("顺序递归", [(n, C_SEQ, f"{n} 步")], f"{n}"),
        ("chunkwise", [(scan, C_ON, f"状态扫描 {scan}"), (solve, C_INTER, f"三角求逆 {solve}")], f"{total}"),
    ]
    bar_h, gap, label_w, pad_t = 30, 26, 84, 12
    height = pad_t + len(rows) * (bar_h + gap)
    parts = [f'<svg viewBox="0 0 {label_w + width + 96} {height}" width="{label_w + width + 96}" '
             f'height="{height}" role="img">']
    for i, (name, segs, tot) in enumerate(rows):
        y = pad_t + i * (bar_h + gap)
        parts.append(f'<text x="{label_w - 10}" y="{y + bar_h / 2 + 4}" font-size="12.5" fill="#374151" '
                     f'text-anchor="end">{html.escape(name)}</text>')
        parts.append(f'<rect x="{label_w}" y="{y}" width="{width}" height="{bar_h}" fill="{C_OFF}" rx="2"/>')
        x = label_w
        for value, colour, tip in segs:
            w = max(2.0, value / n * width)
            parts.append(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{bar_h}" fill="{colour}" rx="2">'
                         f'<title>{html.escape(tip)}</title></rect>')
            x += w
        parts.append(f'<text x="{x + 9}" y="{y + bar_h / 2 + 4}" font-size="12.5" fill="#111827" '
                     f'font-weight="600">{tot}</text>')
        if len(segs) > 1:
            detail = " + ".join(t for _, _, t in segs)
            parts.append(f'<text x="{label_w}" y="{y + bar_h + 15}" font-size="10.5" fill="#6b7280">'
                         f'{html.escape(detail)}</text>')
    parts.append(f'<text x="{label_w}" y="{pad_t - 1}" font-size="10.5" fill="#9aa1a9">'
                 f'序列长度 n={n}，chunk={block}</text>')
    parts.append("</svg>")
    return "".join(parts)


def svg_grid(layers, size, cell=15, split=None, block=BLOCK, caption=""):
    """layers: list of (bool_mask, colour) painted in order; later wins."""
    pad_l, pad_t, pad_b = 34, 8, 26
    w = size * cell
    parts = [
        f'<svg viewBox="0 0 {w + pad_l + 8} {w + pad_t + pad_b}" '
        f'width="{w + pad_l + 8}" height="{w + pad_t + pad_b}" role="img">'
    ]
    parts.append(f'<rect x="{pad_l}" y="{pad_t}" width="{w}" height="{w}" fill="{C_OFF}"/>')

    painted = {}
    for mask, colour in layers:
        idx = mask.nonzero()
        for r, c in idx.tolist():
            painted[(r, c)] = colour
    for (r, c), colour in painted.items():
        parts.append(
            f'<rect x="{pad_l + c * cell}" y="{pad_t + r * cell}" '
            f'width="{cell}" height="{cell}" fill="{colour}"/>'
        )

    for p in range(0, size + 1, block):
        x = pad_l + p * cell
        y = pad_t + p * cell
        parts.append(f'<line x1="{x}" y1="{pad_t}" x2="{x}" y2="{pad_t + w}" stroke="{C_GRID}" stroke-width="1"/>')
        parts.append(f'<line x1="{pad_l}" y1="{y}" x2="{pad_l + w}" y2="{y}" stroke="{C_GRID}" stroke-width="1"/>')
    if split is not None:
        x = pad_l + split * cell
        y = pad_t + split * cell
        parts.append(f'<line x1="{x}" y1="{pad_t}" x2="{x}" y2="{pad_t + w}" stroke="{C_SPLIT}" stroke-width="2.5"/>')
        parts.append(f'<line x1="{pad_l}" y1="{y}" x2="{pad_l + w}" y2="{y}" stroke="{C_SPLIT}" stroke-width="2.5"/>')

    for p in range(0, size, block):
        parts.append(
            f'<text x="{pad_l - 6}" y="{pad_t + p * cell + 11}" font-size="9" fill="#6b7280" '
            f'text-anchor="end">{p}</text>'
        )
        parts.append(
            f'<text x="{pad_l + p * cell + 2}" y="{pad_t + w + 12}" font-size="9" fill="#6b7280">{p}</text>'
        )
    parts.append(
        f'<text x="{pad_l}" y="{pad_t + w + 24}" font-size="9.5" fill="#9aa1a9">{html.escape(caption)}</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


def legend(items):
    chips = "".join(
        f'<span class="chip"><i style="background:{c}"></i>{html.escape(t)}</span>' for c, t in items
    )
    return f'<div class="legend">{chips}</div>'


def figure(title, subtitle, svg, lg=""):
    return (
        f'<figure class="panel"><h4>{html.escape(title)}</h4>'
        f'<p class="sub">{subtitle}</p>{svg}{lg}</figure>'
    )


def build():
    full_tr = training_full_mask()
    lin_tr = causal_visibility(2 * N)
    bd, obc, bc = training_mask_components()

    full_inf = inference_full_mask()
    lin_inf = causal_visibility(N)

    stats = {
        "tr_full": int(full_tr.sum()),
        "tr_lin": int(lin_tr.sum()),
        "tr_total": full_tr.numel(),
        "tr_lost": int((full_tr & ~lin_tr).sum()),
        "tr_extra": int((~full_tr & lin_tr).sum()),
        "cond_full": int(full_tr[:N, N:].sum()),
        "cond_lin": int(lin_tr[:N, N:].sum()),
        "inf_full": int(full_inf.sum()),
        "inf_lin": int(lin_inf.sum()),
        "inf_total": full_inf.numel(),
        "inf_lost": int((full_inf & ~lin_inf).sum()),
        "inf_extra": int((~full_inf & lin_inf).sum()),
    }

    intra, inter = chunk_decomposition_masks()
    stats.update({
        "chunk_n": CHUNK_N,
        "chunk_b": CHUNK_B,
        "chunk_intra": int(intra.sum()),
        "chunk_inter": int(inter.sum()),
        "real_n": REAL_N,
        "real_chunk": REAL_CHUNK,
        "depth_scan": REAL_N // REAL_CHUNK,
        "depth_solve": REAL_CHUNK - 1,
        "depth_total": REAL_N // REAL_CHUNK + REAL_CHUNK - 1,
        "depth_ratio": round(REAL_N / (REAL_N // REAL_CHUNK + REAL_CHUNK - 1)),
    })

    fig_chunk = figure(
        "因果视野在 chunkwise 下的两种命运",
        f"n={CHUNK_N}，chunk={CHUNK_B}（4 个 chunk）。灰线为 chunk 边界",
        svg_grid([(intra, C_INTRA), (inter, C_INTER)], CHUNK_N, cell=17, block=CHUNK_B,
                 caption="行 = query，列 = key"),
        legend([
            (C_INTRA, f"块内：显式物化的 B×B 精确交互，所有 chunk 并行（{stats['chunk_intra']} 格）"),
            (C_INTER, f"跨块：压缩进 d_k×d_v 状态，串行传递、有损（{stats['chunk_inter']} 格）"),
        ]),
    )

    fig_depth = (
        '<figure class="panel wide"><h4>串行深度</h4>'
        '<p class="sub">chunk 内的三角求逆虽然也是 B 步，但所有 chunk 共享，与序列长度无关</p>'
        f'{svg_depth_bars()}</figure>'
    )

    fig_components = figure(
        "训练 · full_attention 拿到的 block_diff_mask 三块结构",
        f"打包序列 <code>[xt(0..{N-1}) ; x0({N}..{2*N-1})]</code>，红线为 xt/x0 边界，灰线为 block 边界",
        svg_grid([(bd, C_BD), (obc, C_OBC), (bc, C_BC)], 2 * N, split=N,
                 caption="行 = query，列 = key"),
        legend([
            (C_BD, "M_BD 块对角：噪声块内部双向"),
            (C_OBC, f"M_OBC 偏移块因果：xt 块 i 读干净的 x0 块 <i（{stats['cond_full']} 格）"),
            (C_BC, "M_BC 块因果：x0 分支自身"),
        ]),
    )

    fig_tr_full = figure(
        "训练 · full_attention（8/32 层）",
        "block_diff_mask 原样",
        svg_grid([(full_tr, C_ON)], 2 * N, split=N,
                 caption=f"可见 {stats['tr_full']}/{stats['tr_total']}"),
    )
    fig_tr_lin = figure(
        "训练 · linear_attention（24/32 层）",
        "只拿到 padding mask → 等效为整条打包流上的因果三角",
        svg_grid([(lin_tr, C_ON)], 2 * N, split=N,
                 caption=f"可见 {stats['tr_lin']}/{stats['tr_total']}"),
    )
    fig_tr_diff = figure(
        "训练 · 差异",
        "linear 相对 full 丢了什么、多看了什么",
        svg_grid([(full_tr & lin_tr, C_SHARED),
                  (full_tr & ~lin_tr, C_FULL_ONLY),
                  (~full_tr & lin_tr, C_LIN_ONLY)], 2 * N, split=N,
                 caption="行 = query，列 = key"),
        legend([
            (C_SHARED, "两者都可见"),
            (C_FULL_ONLY, f"full 有、linear 看不到（{stats['tr_lost']} 格）"),
            (C_LIN_ONLY, f"linear 多看、full 屏蔽（{stats['tr_extra']} 格）"),
        ]),
    )

    fig_inf_full = figure(
        "推理 · full_attention",
        "block-causal + 块内双向",
        svg_grid([(full_inf, C_ON)], N, caption=f"可见 {stats['inf_full']}/{stats['inf_total']}"),
    )
    fig_inf_lin = figure(
        "推理 · linear_attention",
        "mask=None → 因果递归",
        svg_grid([(lin_inf, C_ON)], N, caption=f"可见 {stats['inf_lin']}/{stats['inf_total']}"),
    )
    fig_inf_diff = figure(
        "推理 · 差异",
        "黄色为 0：跨块差异消失，只剩块内",
        svg_grid([(full_inf & lin_inf, C_SHARED),
                  (full_inf & ~lin_inf, C_FULL_ONLY),
                  (~full_inf & lin_inf, C_LIN_ONLY)], N,
                 caption="行 = query，列 = key"),
        legend([
            (C_SHARED, "两者都可见"),
            (C_FULL_ONLY, f"full 有、linear 看不到（{stats['inf_lost']} 格）"),
            (C_LIN_ONLY, f"linear 多看（{stats['inf_extra']} 格）"),
        ]),
    )

    return stats, dict(
        components=fig_components,
        tr=fig_tr_full + fig_tr_lin + fig_tr_diff,
        inf=fig_inf_full + fig_inf_lin + fig_inf_diff,
        chunk=fig_chunk,
        depth=fig_depth,
    )


CSS = """
:root{--fg:#1f2933;--muted:#6b7280;--line:#e3e6ea;--bg:#ffffff;--soft:#f7f9fb;--accent:#2f6fb3;--warn:#d1495b}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
 font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Hiragino Sans GB","Microsoft YaHei","Noto Sans CJK SC",sans-serif;
 line-height:1.75;font-size:15px}
.wrap{max-width:1120px;margin:0 auto;padding:56px 28px 96px}
h1{font-size:30px;line-height:1.35;margin:0 0 10px;letter-spacing:-.01em}
.lede{color:var(--muted);margin:0 0 40px;font-size:15px}
h2{font-size:21px;margin:52px 0 14px;padding-top:22px;border-top:1px solid var(--line)}
h3{font-size:16.5px;margin:30px 0 10px}
h4{font-size:13.5px;margin:0 0 2px;font-weight:600}
p{margin:0 0 14px}
code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:.88em;
 background:var(--soft);border:1px solid var(--line);border-radius:4px;padding:1px 5px}
pre{background:#1f2933;color:#e6edf3;border-radius:8px;padding:16px 18px;overflow-x:auto;
 font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:12.5px;line-height:1.65;margin:0 0 8px}
pre code{background:none;border:none;padding:0;color:inherit;font-size:inherit}
.src{color:var(--muted);font-size:12px;margin:-2px 0 20px}
.tldr{background:var(--soft);border:1px solid var(--line);border-left:3px solid var(--accent);
 border-radius:0 8px 8px 0;padding:18px 22px;margin:0 0 34px}
.tldr p:last-child{margin-bottom:0}
.figs{display:flex;flex-wrap:wrap;gap:26px;margin:20px 0 8px;align-items:flex-start}
.panel{margin:0;flex:0 0 auto;max-width:100%}
.panel .sub{color:var(--muted);font-size:12px;margin:0 0 8px}
.legend{display:flex;flex-direction:column;gap:3px;margin-top:8px}
.chip{display:flex;align-items:center;gap:7px;font-size:11.5px;color:#4b5563}
.chip i{width:11px;height:11px;border-radius:2px;flex:0 0 auto}
table{border-collapse:collapse;width:100%;margin:14px 0 22px;font-size:13.5px}
th,td{border:1px solid var(--line);padding:9px 12px;text-align:left;vertical-align:top}
th{background:var(--soft);font-weight:600}
td.num{font-variant-numeric:tabular-nums;white-space:nowrap}
.bad{color:var(--warn);font-weight:600}
.ok{color:#2d6a4f;font-weight:600}
.note{border:1px solid var(--line);border-radius:8px;padding:14px 18px;background:var(--soft);margin:0 0 20px}
.note strong{color:var(--accent)}
.panel.wide{width:100%}
.eq{margin:16px 0 18px;padding:14px 18px;background:#fbfcfd;border:1px solid var(--line);
 border-radius:8px;text-align:center;overflow-x:auto;
 font-family:"Cambria Math",Cambria,Georgia,"Times New Roman",serif;font-size:17px;line-height:2.1}
.eq .sep{display:inline-block;width:34px}
.eq .tag{float:right;color:var(--muted);font-size:12px;font-family:inherit}
var{font-style:italic}
sub,sup{font-size:.7em;line-height:0}
.mat{font-weight:600;font-style:normal}
.brace{display:flex;gap:10px;align-items:flex-start;margin:0 0 14px}
.brace .k{flex:0 0 96px;color:var(--muted);font-size:12.5px;padding-top:2px}
.brace .v{flex:1}
footer{margin-top:60px;padding-top:18px;border-top:1px solid var(--line);color:var(--muted);font-size:12.5px}
"""


def render(stats, figs):
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Linear Attention 与 Block-Diffusion 训练</title>
<style>{CSS}</style>
</head>
<body>
<div class="wrap">

<h1>为什么 Linear Attention 没法按 block-diffusion 的方式训练</h1>
<p class="lede">DiffusionVL-Qwen3.5 · Gated DeltaNet 与 BD3-LM 掩码的结构性冲突 · 图表由仓库内真实的
<code>block_diff_mask</code> 计算生成</p>

<div class="tldr">
<p><strong>一句话结论：</strong>block-diffusion 的语义是通过<strong>注意力掩码</strong>表达的，
而 linear attention 的因果性不在掩码里、在<strong>算子结构</strong>里，所以掩码这条路对它根本不通。</p>
<p>拆开看是两件性质不同的事：<strong>块内双向</strong>——linear attention 有能力精确实现，但必须重新定义算子，
不是加一个 mask 就行；<strong>跨块精确检索</strong>——永远做不到，因为固定大小的状态压缩是 linear attention 的定义本身。</p>
<p>Qwen3.5-9B 是 24 层 linear + 8 层 full（full 位于第 3、7、11、…、31 层）。
当前实现里 block-diffusion 语义<strong>100% 由那 8 层 full attention 承载</strong>，24 层 linear 完全没有参与。</p>
<p class="src" style="margin:10px 0 0">读法：第一、二节推导 Gated DeltaNet 的 chunkwise 算法（结论性的分解式后面反复要用）；
第三到五节看掩码；第六节是冲突的根源；第七、八节是可选方案与已落地的修复。
只关心结论可以直接跳到第五节的表格。</p>
</div>

<h2>一、Gated DeltaNet 的顺序形式</h2>

<p>先把基准摆出来。整个算子就是下面 5 行，状态 <var>S</var><sub><var>t</var></sub> ∈ ℝ<sup><var>d</var><sub>k</sub>×<var>d</var><sub>v</sub></sup>
是一张"键→值"的关联表：</p>

<pre><code>last_recurrent_state = last_recurrent_state * g_t
kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2)
delta = (v_t - kv_mem) * beta_t
last_recurrent_state = last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)</code></pre>
<p class="src">transformers/models/qwen3_5/modeling_qwen3_5.py · <code>torch_recurrent_gated_delta_rule</code> L361-365</p>

<p>每来一个 token：整体衰减 <var>α</var><sub><var>t</var></sub> = <var>e</var><sup><var>g</var><sub><var>t</var></sub></sup>，
用 <var>k</var><sub><var>t</var></sub> 查表得到当前预测，算出<strong>预测误差</strong>，按写入强度
<var>β</var><sub><var>t</var></sub> 以外积写回，最后用 <var>q</var><sub><var>t</var></sub> 读表。</p>

<div class="eq">
<var>S</var><sub><var>t</var></sub> = <var>α</var><sub><var>t</var></sub><var>S</var><sub><var>t</var>−1</sub>
+ <var>k</var><sub><var>t</var></sub><var>u</var><sub><var>t</var></sub><sup>⊤</sup>
<span class="sep"></span>
<var>u</var><sub><var>t</var></sub> = <var>β</var><sub><var>t</var></sub>(<var>v</var><sub><var>t</var></sub> −
(<var>α</var><sub><var>t</var></sub><var>S</var><sub><var>t</var>−1</sub>)<sup>⊤</sup><var>k</var><sub><var>t</var></sub>)
<span class="sep"></span>
<var>o</var><sub><var>t</var></sub> = <var>S</var><sub><var>t</var></sub><sup>⊤</sup><var>q</var><sub><var>t</var></sub>
</div>

<p>这是 delta rule 的要点：<strong>不是无脑累加，而是先擦除旧关联再写入修正量</strong>，本质是一步在线最小二乘。
代价是 <var>n</var> 步串行，每步只做一个 rank-1 外积——FLOPs 很低，但 GPU 利用率极差。</p>

<h2>二、串行递归怎么拆成 chunkwise 并行</h2>

<p>一句话：<strong>chunk 内部不维护那个 <var>d</var><sub>k</sub>×<var>d</var><sub>v</sub> 的大状态，
改到「<var>B</var> 个 key 张成的系数空间」里算，状态只在 chunk 边界上传递。</strong></p>

<p>障碍是两条串行链交织：<var>S</var><sub><var>t</var></sub> 要等 <var>u</var><sub><var>t</var></sub>，
而 <var>u</var><sub><var>t</var></sub> 又要等 <var>S</var><sub><var>t</var>−1</sub>。拆解分两步走。</p>

<h3>第一步：把 <var>u</var> 当已知，状态链就退化成线性递归</h3>

<p>若 <var>u</var><sub><var>t</var></sub> 已知，递归的系数就全部已知且无耦合，可以直接展开成闭式。
记 chunk 内累积衰减 <var>G</var><sub><var>t</var></sub> = ∑<sub><var>s</var>≤<var>t</var></sub><var>g</var><sub><var>s</var></sub>，
<var>S</var><sub>0</sub> 为进入 chunk 的状态：</p>

<div class="eq">
<var>S</var><sub><var>t</var></sub> = <var>e</var><sup><var>G</var><sub><var>t</var></sub></sup><var>S</var><sub>0</sub>
+ ∑<sub><var>s</var>≤<var>t</var></sub>
<var>e</var><sup><var>G</var><sub><var>t</var></sub>−<var>G</var><sub><var>s</var></sub></sup>
<var>k</var><sub><var>s</var></sub><var>u</var><sub><var>s</var></sub><sup>⊤</sup>
</div>

<p>代入 <var>o</var><sub><var>t</var></sub> = <var>S</var><sub><var>t</var></sub><sup>⊤</sup><var>q</var><sub><var>t</var></sub>，
注意外积 <var>k</var><sub><var>s</var></sub><var>u</var><sub><var>s</var></sub><sup>⊤</sup> 被 <var>q</var><sub><var>t</var></sub>
一乘就塌缩成标量点积：</p>

<div class="eq">
<var>o</var><sub><var>t</var></sub> =
<span style="color:#c8a24a"><var>e</var><sup><var>G</var><sub><var>t</var></sub></sup>
<var>S</var><sub>0</sub><sup>⊤</sup><var>q</var><sub><var>t</var></sub></span>
+
<span style="color:#2f6fb3">∑<sub><var>s</var>≤<var>t</var></sub>
<var>e</var><sup><var>G</var><sub><var>t</var></sub>−<var>G</var><sub><var>s</var></sub></sup>
(<var>q</var><sub><var>t</var></sub>·<var>k</var><sub><var>s</var></sub>)<var>u</var><sub><var>s</var></sub></span>
<div style="font-size:11.5px;color:#6b7280;font-family:inherit;margin-top:2px">
<span style="color:#c8a24a">跨 chunk 项</span>　+　<span style="color:#2f6fb3">chunk 内项</span></div>
</div>

<p><strong>关键变化在这里。</strong>右边那个求和对所有 <var>t</var> 同时写出来，
就是一次矩阵乘 (<span class="mat">Q</span><span class="mat">K</span><sup>⊤</sup> ⊙ <span class="mat">D</span>)<span class="mat">U</span>，
其中 <span class="mat">D</span><sub><var>ts</var></sub> = <var>e</var><sup><var>G</var><sub><var>t</var></sub>−<var>G</var><sub><var>s</var></sub></sup>
且下三角。原本按时间串行的累加，变成了一个 <var>B</var>×<var>B</var> 的稠密矩阵乘。</p>

<p>本质原因是：<strong>chunk 内一共只写入了 <var>B</var> 个 rank-1 更新，它对输出的全部贡献落在一个 <var>B</var> 维子空间里。</strong>
既然如此，就没必要在 chunk 内部把大状态一步步搭出来。</p>

<div class="figs">{figs['chunk']}</div>

<p>这张图就是整个 chunkwise 的几何直觉：蓝色的块对角三角是 chunk 内部，被显式物化成精确的 <var>B</var>×<var>B</var> 矩阵；
黄色的部分是跨 chunk 的历史，全部被压进 <var>S</var><sub>0</sub> 那一个矩阵里。
<strong>chunk size 就是「精确」与「压缩」之间的那条分界线。</strong></p>

<h3>第二步：<var>u</var> 自己满足一个三角方程组</h3>

<p><var>u</var> 当然不是已知的。但把闭式代回它的定义会发现，它对历史的依赖同样塌缩成标量。
写出写入前的状态 <var>P</var><sub><var>t</var></sub> =
<var>e</var><sup><var>G</var><sub><var>t</var></sub></sup><var>S</var><sub>0</sub> +
∑<sub><var>s</var>&lt;<var>t</var></sub><var>e</var><sup><var>G</var><sub><var>t</var></sub>−<var>G</var><sub><var>s</var></sub></sup><var>k</var><sub><var>s</var></sub><var>u</var><sub><var>s</var></sub><sup>⊤</sup>，
则：</p>

<div class="eq">
<var>u</var><sub><var>t</var></sub> + ∑<sub><var>s</var>&lt;<var>t</var></sub>
<span class="mat">L</span><sub><var>ts</var></sub><var>u</var><sub><var>s</var></sub>
= <var>β</var><sub><var>t</var></sub><var>v</var><sub><var>t</var></sub> −
<var>β</var><sub><var>t</var></sub><var>e</var><sup><var>G</var><sub><var>t</var></sub></sup>
<var>S</var><sub>0</sub><sup>⊤</sup><var>k</var><sub><var>t</var></sub>
<span class="sep"></span>
<span class="mat">L</span><sub><var>ts</var></sub> = <var>β</var><sub><var>t</var></sub>
<var>e</var><sup><var>G</var><sub><var>t</var></sub>−<var>G</var><sub><var>s</var></sub></sup>
(<var>k</var><sub><var>t</var></sub>·<var>k</var><sub><var>s</var></sub>)
</div>

<p>写成矩阵形式就是一个严格下三角的线性方程组：</p>

<div class="eq">
(<span class="mat">I</span> + <span class="mat">L</span>)<span class="mat">U</span> =
diag(<var>β</var>)<span class="mat">V</span> − diag(<var>β</var>)diag(<var>e</var><sup><var>G</var></sup>)<span class="mat">K</span><var>S</var><sub>0</sub>
<span class="sep"></span>
<span class="mat">T</span> = (<span class="mat">I</span> + <span class="mat">L</span>)<sup>−1</sup>
</div>

<p><span class="mat">L</span> 的每个元素都只是一对 key 的点积乘个标量，<strong>全部可以并行算出来</strong>。
这就是所谓的 <strong>UT 变换 / WY 表示</strong>：把 <var>B</var> 步串行的"擦除-写入"折叠成一次三角求逆。</p>

<h3>并行到底是从哪冒出来的</h3>

<p>对比两种做法在 chunk 内部做的串行工作：</p>

<table>
<tr><th style="width:22%"></th><th style="width:16%">串行步数</th><th style="width:30%">每步操作对象</th><th>能否跨 chunk 批量</th></tr>
<tr><td>顺序递归</td><td class="num"><var>B</var></td>
    <td class="num"><var>d</var><sub>k</sub>×<var>d</var><sub>v</sub> = 128×128 状态</td>
    <td class="bad">否，chunk 之间有依赖</td></tr>
<tr><td>三角求逆</td><td class="num"><var>B</var></td>
    <td class="num"><var>B</var>×<var>B</var> = 64×64 矩阵</td>
    <td class="ok">是</td></tr>
</table>

<p>步数没变，但第二行那个循环是<strong>所有 chunk 共享的</strong>。看下面的索引 <code>attn[..., i, :i]</code>，
省略号覆盖了 batch、head、chunk 三个维度——它跑 63 次（<code>chunk_size − 1</code>），跟序列长度完全无关。</p>

<pre><code>attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
for i in range(1, chunk_size):
    row = attn[..., i, :i].clone()
    sub = attn[..., :i, :i].clone()
    attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)</code></pre>
<p class="src">同上 L292-297。前向代入法：因为 <span class="mat">L</span> 严格下三角，
Neumann 级数 <span class="mat">I</span>+<span class="mat">L</span>′+<span class="mat">L</span>′²+⋯ 有限项终止</p>

<p>而这个「跨 chunk 批量化」的前提，是下面这行把 chunk 轴 reshape 出来当成了 batch 轴：</p>

<pre><code>query, key, value, k_beta, v_beta = [
    x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, value, k_beta, v_beta)
]
g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)</code></pre>
<p class="src">同上 L283-286</p>

<p>从这行往后，<code>decay_mask</code>、<span class="mat">L</span>、<span class="mat">T</span>、
<code>value = T·βV</code>、<code>k_cumdecay</code> <strong>全部 chunk 一起算完</strong>——它们都不需要
<var>S</var><sub>0</sub>，所以不受 chunk 间依赖的约束。</p>

<h3>剩下的串行只有状态传递</h3>

<pre><code>for i in range(0, total_sequence_length // chunk_size):
    q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
    attn = q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]
    v_prime = (k_cumdecay[:, :, i]) @ last_recurrent_state
    v_new = v_i - v_prime
    attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
    core_attn_out[:, :, i] = attn_inter + attn @ v_new
    last_recurrent_state = (
        last_recurrent_state * g[:, :, i, -1, None, None].exp()
        + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
    )</code></pre>
<p class="src">同上 L309-319。当前环境 <code>fla</code> 未安装，走的就是这条 torch 回退路径</p>

<div class="brace"><div class="k">v_new</div><div class="v">= <span class="mat">U</span>，解出的那组修正量</div></div>
<div class="brace"><div class="k">attn_inter</div><div class="v">= diag(<var>e</var><sup><var>G</var></sup>)<span class="mat">Q</span><var>S</var><sub>0</sub>，跨 chunk 项</div></div>
<div class="brace"><div class="k">attn @ v_new</div><div class="v">chunk 内项，<code>attn[t,s]</code> = (<var>q</var><sub><var>t</var></sub>·<var>k</var><sub><var>s</var></sub>)<var>e</var><sup><var>G</var><sub><var>t</var></sub>−<var>G</var><sub><var>s</var></sub></sup></div></div>
<div class="brace"><div class="k">状态更新</div><div class="v">闭式 <var>S</var><sub><var>B</var></sub> = <var>e</var><sup><var>G</var><sub><var>B</var></sub></sup><var>S</var><sub>0</sub> + ∑<sub><var>t</var></sub><var>e</var><sup><var>G</var><sub><var>B</var></sub>−<var>G</var><sub><var>t</var></sub></sup><var>k</var><sub><var>t</var></sub><var>u</var><sub><var>t</var></sub><sup>⊤</sup></div></div>

<div class="note">
<p><strong>一个容易看错的地方：</strong><code>value</code> 在循环外被原地覆盖成了
<code>value = attn @ v_beta</code>（即 <span class="mat">T</span>diag(<var>β</var>)<span class="mat">V</span>），
所以循环里的 <code>v_i</code> <em>已经不是原始 value</em> 了。</p>
</div>

<p>于是总串行深度变成 <var>n</var>/<var>B</var>（状态扫描）+ <var>B</var>−1（三角求逆，全局共享）：</p>

<div class="figs">{figs['depth']}</div>

<p>{stats['depth_scan']} + {stats['depth_solve']} = <strong>{stats['depth_total']}</strong>，
相比原来的 {stats['real_n']} 步降了约 {stats['depth_ratio']} 倍。顺带一提这个式子在
<var>B</var>=√<var>n</var> 时最小（此处约 90），实践中固定取 64 是因为还要兼顾 FLOPs 与 tensor core 对齐。</p>

<table>
<tr><th style="width:24%"></th><th style="width:20%">串行深度</th><th>FLOPs</th></tr>
<tr><td>纯递归</td><td class="num"><var>n</var></td><td class="num">O(<var>n d</var><sub>k</sub><var>d</var><sub>v</sub>)</td></tr>
<tr><td>纯并行（展开成 <var>n</var>²）</td><td class="num">1</td><td class="num">O(<var>n</var>²<var>d</var>)</td></tr>
<tr><td><strong>chunkwise</strong></td><td class="num"><var>n</var>/<var>B</var> + <var>B</var>−1</td>
    <td class="num">O(<var>nBd</var> + <var>n d</var><sub>k</sub><var>d</var><sub>v</sub>)</td></tr>
</table>

<div class="note">
<p><strong>这一节的结论，是后面所有讨论的基础：</strong>串行递归之所以能拆开，
是因为 delta rule 对历史的依赖最终都以<strong>点积</strong>的形式塌缩成标量——
无论是 <var>o</var><sub><var>t</var></sub> 里的 <var>q</var><sub><var>t</var></sub>·<var>k</var><sub><var>s</var></sub>，
还是 <var>u</var><sub><var>t</var></sub> 里的 <var>k</var><sub><var>t</var></sub>·<var>k</var><sub><var>s</var></sub>。
chunk 内的全部时间耦合可以用一个 <var>B</var>×<var>B</var> 矩阵完整表示，大状态只在 chunk 边界露面。</p>
</div>

<h2>三、BD3-LM 训练时的掩码长什么样</h2>

<p>BD3-LM 把噪声序列和干净序列拼成一条长度 <code>2n</code> 的流：
<code>bd3lm_inputs = cat([xt_embeds, inputs_embeds], dim=1)</code>，
再用 <code>block_diff_mask</code> 让噪声块去读干净的前序块。这个掩码由三块拼成：</p>

<div class="figs">{figs['components']}</div>

<p>橙色的 <strong>M_OBC（偏移块因果）</strong> 就是 BD3-LM 的命脉：它让 xt 块 i 去读 <em>x0</em> 块 &lt;i，
也就是"用干净的历史，去噪当前块"。注意它严格在对角线下方偏移一格，所以 xt 块 0 读不到任何 x0。</p>

<h2>四、两类层实际拿到了什么</h2>

<p>问题出在下面这段：full attention 拿到 4D 的 <code>block_diff_mask</code>，
linear attention 只拿到一个 padding mask。</p>

<pre><code>linear_mask = None
if attention_mask is not None and attention_mask.dim() == 2:
    linear_mask = torch.cat([attention_mask, attention_mask], dim=1).bool()
model_mask = {{"full_attention": attention_mask_4d, "linear_attention": linear_mask}}</code></pre>
<p class="src">train/llava/model/language_model/llava_diffusionvl_qwen3_5.py · <code>DiffusionVLQwen3_5ForCausalLM_Base.forward</code></p>

<div class="figs">{figs['tr']}</div>

<p>中间那张图是 linear attention 的<strong>等效可见性</strong>（它并不真的存在掩码张量）：整条 2n 流上一条朴素的因果三角。
右图的差异揭示了两个方向的错位：</p>

<ul>
<li><span class="bad">红色 {stats['tr_lost']} 格</span>：full 有而 linear 看不到。包含块对角线的右上半（块内未来 token），
以及整块 M_OBC 区域。</li>
<li><span style="color:#b08900;font-weight:600">黄色 {stats['tr_extra']} 格</span>：linear 多看到、而 full <em>刻意屏蔽</em>的。
全部集中在左下的 xt→xt 区域，也就是<strong>噪声版本</strong>的前序块。</li>
</ul>

<p>最要命的一个数字：<strong>xt 行看向 x0 列的条件通路，full attention 有 {stats['cond_full']} 格，
linear attention 是 <span class="bad">{stats['cond_lin']} 格</span>。</strong>
BD3-LM 赖以工作的干净前缀条件通道，在 24/32 的层上完全不存在，取而代之的是被黄色区域填满的噪声前缀。</p>

<h2>五、推理时的掩码</h2>

<p>推理没有拼接，<code>generate_with_bd3lm</code> 逐 block 前向配 cache。</p>

<div class="figs">{figs['inf']}</div>

<p>差异图里<strong>黄色归零</strong>，红色只剩 {stats['inf_lost']} 格、全是块内未来 token。这个对比很关键，它把问题分成了两类：</p>

<table>
<tr><th style="width:16%">差异</th><th style="width:22%">训练</th><th style="width:22%">推理</th><th>性质</th></tr>
<tr>
  <td><strong>块内</strong><br>（红色）</td>
  <td>存在</td><td>存在，形态一致</td>
  <td><span class="ok">容量上限</span>。训练推理一致，不产生分布偏移。块内的右→左混合只能在 8 层 full attention 里发生，
  最前面 3 层完全退化成因果 LM。</td>
</tr>
<tr>
  <td><strong>跨块</strong><br>（黄色 + M_OBC 红区）</td>
  <td>状态来自<strong>噪声</strong>历史</td>
  <td>状态来自<strong>干净</strong>历史</td>
  <td><span class="bad">训练/推理分布不一致</span>。同一组权重在两种分布下被训练和使用，
  而且正好落在承载长程状态的那 24 层上。</td>
</tr>
</table>

<h2>六、为什么不能"给 linear attention 也加个掩码"</h2>

<p>因为它的因果性压根不由掩码决定。回到第二节推出的分解式
<code>out = attn_inter + attn @ v_new</code>——输出的两项恰好对应掩码的两块，
但两项的因果性都写死在算子结构里，没有可以插掩码的位置。</p>

<h3>跨块项 <code>attn_inter</code> —— 语义上本来就是 block-causal</h3>
<p>chunk 内每个 query 都乘同一个 <code>last_recurrent_state</code>，前序 chunk 整体可见、块内位置不区分先后。
所以只要让 chunk 边界对齐 diffusion block，M_OBC 那种"前序块整体可见"的<strong>支撑模式</strong>是天然支持的。</p>
<p>但支撑模式不等于保真度：前序块被压进一个固定大小的 <code>d_k × d_v</code> 状态矩阵，还带指数衰减。
full attention 的 KV cache 能精确检索任意历史 token，linear attention 只能给一个有损的低秩摘要。
<strong>这一条不是实现缺陷，是 linear attention 的定义</strong>，任何掩码或算子微调都消除不了。</p>

<h3>块内项 <code>attn @ v_new</code> —— 因果性焊死在两处</h3>

<p>这一项来自第二节的三角方程组 <span class="mat">T</span> = (<span class="mat">I</span>+<span class="mat">L</span>)<sup>−1</sup>
与衰减矩阵 <span class="mat">D</span>。想让它变成双向，要过两关。</p>

<p class="src">顺带一提，<code>torch_chunk_gated_delta_rule</code> L306 那个
<code>mask = torch.triu(..., diagonal=1)</code> 从未被使用，是死代码——块内因果性完全由
<code>decay_mask</code> 的 <code>tril</code> 提供。</p>

<p><strong>第一层阻碍：衰减的方向性。</strong><code>g</code> 是负增量的 cumsum，
<code>decay_mask[t,s] = exp(g_t − g_s)</code> 在 <code>t &gt; s</code> 时小于 1（衰减），
在 <code>t &lt; s</code> 时会大于 1 直接爆炸。直接去掉 <code>tril</code> 是不行的，必须重新定义对称衰减，
比如换成 <code>exp(−|g_t − g_s|)</code>。这层可解。</p>

<p><strong>第二层阻碍（本质）：UT 变换是一个三角矩阵求逆。</strong>
第二节里那个前向代入循环算的是 <span class="mat">T</span> = (<span class="mat">I</span>+<span class="mat">L</span>)<sup>−1</sup>，
<span class="mat">L</span> 严格下三角——正因为严格下三角，Neumann 级数才有限项终止，求逆才廉价。
它编码的是 delta rule 的 WY 表示语义：<em>每个 token 先擦掉它之前写入的、与自己 key 相关的记忆，再写入自己的 value。</em>
三角性是"先后顺序"这件事本身，不是一个可选的可见性约束。</p>

<p>所以"双向 delta rule"不是掩码选择问题，而是要先回答：token t 去擦除一个排在它之后的 key，是什么意思？</p>

<div class="note">
<p><strong>回到第二节那张分解图：</strong>块内的 <code>q_i @ k_i.T</code> 是一个<strong>显式物化的 B×B 矩阵</strong>，
块内任意两 token 之间是精确的 pairwise 交互，没有低秩压缩——和 softmax attention 的差别只是没有 softmax。
压缩只发生在跨块的 <code>last_recurrent_state</code> 上。</p>
<p>也就是说：<strong>block-diffusion 唯一的硬需求（块内对称双向），恰好是 linear attention 有能力精确满足的；
做不到的跨块精确检索，反而不是 block-diffusion 特有的需求</strong>——它在自回归场景下同样有损，
只是大家习惯了由 full attention 层兜底。</p>
</div>

<h2>七、如果要让 linear 层真的参与块内双向</h2>

<table>
<tr><th style="width:18%">方案</th><th style="width:40%">做法</th><th>代价与风险</th></tr>
<tr><td><strong>全量求解</strong><br><span class="ok">已实现</span></td>
<td>三角求逆换成满矩阵求解 <code>(I + diag(β)(KKᵀ ⊙ D))U = diag(β)(V − diag(e<sup>G</sup>)K S₀)</code>，
<code>D</code> 用对称衰减 <code>exp(−|G_t − G_s|)</code></td>
<td>数学上良定（Laplacian 核 PSD，对角缩放后可逆），复杂度同阶。语义从"在线最小二乘"变成
"块内批量最小二乘"，反而更契合 diffusion 的联合去噪。但预训练权重没在这个算子下训过，
需要当作新算子重新适配，见第八节。</td></tr>
<tr><td><strong>双向扫描</strong></td>
<td>块内正向、反向各跑一次因果递归后融合</td>
<td>视觉 SSM 里的成熟做法，最稳；但 24 层的 linear 计算量翻倍，且要引入新的融合参数。</td></tr>
<tr><td><strong>不动</strong></td>
<td>承认块内双向只由 8 层 full attention 提供</td>
<td>零成本。推理侧 linear 相对 full 只少 {stats['inf_lost']}/{stats['inf_total']} 格，且训练推理形态一致，是纯容量问题。</td></tr>
</table>

<h2>八、代码里已经落地的部分</h2>

<h3>8.1 跨块条件（默认开启）</h3>

<p>跨块那条 train/inference 不一致是<strong>明确的错误</strong>而非能力上限，
且不需要触碰 kernel 数学，已经修掉了。做法是给 linear 层重建递归结构：</p>

<ul>
<li>进入 block i 的状态<strong>只由 x0 块 &lt;i 累积</strong>；</li>
<li>xt token <strong>仅作查询、永不写入状态</strong>（<code>output_final_state=False</code>，
并把 block 轴折进 batch 轴，所有 xt 块一次算完）；</li>
<li>causal conv 的左上下文取自 <strong>x0 块 i−1 的尾部</strong>，对齐推理时从已提交块恢复的 conv 状态。</li>
</ul>

<p>实现位于 <code>DiffusionVLQwen3_5GatedDeltaNet</code>，由 <code>bd3lm_linear_x0_conditioning</code> 开关控制（默认开启）。
依赖性测试确认修复后 <code>xt→x0</code> 条件通路从 0 恢复到全部命中，且 xt 块 i 的输出对
<code>xt_{{&lt;i}}</code> 与 <code>x0_{{≥i}}</code> 严格无依赖。</p>

<div class="note">
<p><strong>成本提示：</strong>x0 扫描按 diffusion block 逐块调用 kernel，递归步数是 <code>n/block_size</code>，
而非后端默认的 <code>2n/64</code>。<code>block_size=64</code> 时反而比原路径更省（只扫 x0 半边）；
<code>block_size=8</code> 时步数与状态显存约为原来的 4 倍。当前训练脚本默认 <code>BD3LM_BLOCK_SIZE=8</code>，建议上调。</p>
</div>

<h3>8.2 块内双向（默认关闭）</h3>

<p>第七节的"全量求解"也实现了，由 <code>bd3lm_linear_block_bidirectional</code> 控制。关键在于把
<strong>"读"和"写状态"拆成两条路</strong>——这样才不会为了块内双向重新引入一个训推不一致：</p>

<table>
<tr><th style="width:16%"></th><th style="width:34%">训练</th><th style="width:34%">推理</th><th>算子</th></tr>
<tr><td><strong>读</strong></td><td>xt 半边（输出即 loss）</td><td>每个去噪 step 的当前块</td>
    <td><span class="ok">全量求解，块内双向，不写状态</span></td></tr>
<tr><td><strong>写状态</strong></td><td>x0 半边扫描（输出丢弃）</td><td>commit pass（输出丢弃）</td>
    <td>三角求解，保持因果</td></tr>
</table>

<p>之所以能这么切：训练时 x0 半边的 hidden state 本来就被
<code>hidden_states[:, :n]</code> 丢掉，推理时 commit pass 也只是为了写 cache。
于是"记忆怎么建"这条路径完全保留预训练语义，只有"当前块怎么读"变成了块内无序。</p>

<p>对称衰减取 <code>exp(−|G_t − G_s|)</code>，正好是 kernel 自己那个 <code>tril</code> 衰减的对称延拓；
把它限回下三角，实现会<strong>逐值退化成官方 kernel</strong>（实测 <code>max|diff| = 3e-8</code>，纯 fp32 舍入），
这条等价性被单测钉住了。跨块项仍带 <code>e<sup>G_t</sup></code> 衰减，所以历史依旧是块因果的。</p>

<div class="note">
<p><strong>为什么它不是"给 linear 加个掩码"：</strong>第六节说的两层阻碍都被正面处理了——
衰减方向性靠对称核解决，三角性靠换成稠密线性解解决。代价是求解从
<code>O(B²)</code> 的前向代入变成 <code>O(B³)</code> 的 LU，且必须显式传 <code>valid_mask</code>：
没有三角性兜底，padding 会反向污染同块的真实 token。</p>
</div>

<footer>
图表由 <code>scripts/diffusionvl_prepare/gen_linear_attention_report.py</code> 生成，
掩码取自仓库内真实的 <code>block_diff_mask</code> 与 <code>generate_with_bd3lm</code>。
掩码图规模 n={N}、block_size={BLOCK}（3 个 block）；chunk 分解图 n={stats['chunk_n']}、chunk={stats['chunk_b']}；
串行深度按 n={stats['real_n']}、chunk={stats['real_chunk']} 估算。
公式与代码引用对应 <code>transformers/models/qwen3_5/modeling_qwen3_5.py</code> 的 torch 回退实现。
</footer>

</div>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        default="/home/noah/workspace/xuemaixuan/data/dvlm/outputs/diffusionvl_qwen3_5_diag/"
                "linear_attention_block_diffusion.html",
    )
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    stats, figs = build()
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(render(stats, figs))

    print(args.out)
    for k, v in stats.items():
        print(f"  {k:10s} = {v}")


if __name__ == "__main__":
    main()
