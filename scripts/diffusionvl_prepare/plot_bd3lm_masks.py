"""Plot the BD3-LM attention mask actually used by full-attention layers next to
the effective visibility of the linear-attention (Gated DeltaNet) layers.

Training packs [xt ; x0] into one 2n sequence. full_attention layers receive
block_diff_mask; linear_attention layers receive only a padding mask, so their
effective receptive field is the plain causal one over the packed stream.
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "train"))
from llava.model.language_model.bd3lm_utils import block_diff_mask

N = 12
BLOCK = 4


def training_full_attn_mask(n=N, block=BLOCK):
    q = torch.arange(n * 2)[:, None]
    kv = torch.arange(n * 2)[None, :]
    return block_diff_mask(b=None, h=None, q_idx=q, kv_idx=kv, block_size=block, n=n).numpy()


def training_linear_visibility(n=N):
    """Padding mask only -> strictly causal recurrence over the packed 2n stream."""
    q = torch.arange(n * 2)[:, None]
    kv = torch.arange(n * 2)[None, :]
    return (kv <= q).numpy()


def inference_full_attn_mask(n=N, block=BLOCK):
    """block_diffusion_mask from generate_with_bd3lm: block-causal, bidirectional inside a block."""
    num_blocks = n // block
    block_mask = torch.tril(torch.ones(num_blocks, num_blocks))
    return block_mask.repeat_interleave(block, 0).repeat_interleave(block, 1).bool().numpy()


def inference_linear_visibility(n=N):
    q = torch.arange(n)[:, None]
    kv = torch.arange(n)[None, :]
    return (kv <= q).numpy()


def draw(ax, mask, title, block=BLOCK, split=None, tick_step=4):
    size = mask.shape[0]
    ax.imshow(mask, cmap=ListedColormap(["#f2f2f2", "#2f6fb3"]), vmin=0, vmax=1,
              interpolation="nearest")
    for pos in range(block, size, block):
        lw, color = (1.6, "#999999")
        ax.axhline(pos - 0.5, color=color, lw=lw)
        ax.axvline(pos - 0.5, color=color, lw=lw)
    if split is not None:
        ax.axhline(split - 0.5, color="#c1121f", lw=2.6)
        ax.axvline(split - 0.5, color="#c1121f", lw=2.6)
    ax.set_title(title, fontsize=10, pad=8)
    ax.set_xlabel("key / kv index", fontsize=8)
    ax.set_ylabel("query index", fontsize=8)
    ticks = list(range(0, size, tick_step))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.tick_params(labelsize=7)
    density = mask.sum() / mask.size
    ax.text(0.99, -0.13, f"visible cells: {int(mask.sum())} / {mask.size} ({density:.0%})",
            transform=ax.transAxes, ha="right", fontsize=7.5, color="#444444")


def draw_diff(ax, full, linear, block=BLOCK, split=None, tick_step=4):
    """0 both off, 1 lost by linear, 2 extra in linear, 3 shared."""
    code = np.zeros_like(full, dtype=int)
    code[full & ~linear] = 1
    code[~full & linear] = 2
    code[full & linear] = 3
    cmap = ListedColormap(["#f2f2f2", "#d1495b", "#e9c46a", "#a8c8e6"])
    ax.imshow(code, cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
    size = full.shape[0]
    for pos in range(block, size, block):
        ax.axhline(pos - 0.5, color="#999999", lw=1.6)
        ax.axvline(pos - 0.5, color="#999999", lw=1.6)
    if split is not None:
        ax.axhline(split - 0.5, color="#c1121f", lw=2.6)
        ax.axvline(split - 0.5, color="#c1121f", lw=2.6)
    ax.set_title("Diff: what linear layers lose vs. gain", fontsize=10, pad=8)
    ax.set_xlabel("key / kv index", fontsize=8)
    ax.set_ylabel("query index", fontsize=8)
    ticks = list(range(0, size, tick_step))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.tick_params(labelsize=7)
    ax.legend(handles=[
        Patch(facecolor="#a8c8e6", label="visible to both"),
        Patch(facecolor="#d1495b", label=f"full only - linear cannot see ({int((full & ~linear).sum())})"),
        Patch(facecolor="#e9c46a", label=f"linear only - full masks it out ({int((~full & linear).sum())})"),
    ], loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=7.5, frameon=False, ncol=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", default="/home/noah/workspace/xuemaixuan/data/dvlm/outputs/diffusionvl_qwen3_5_diag")
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "Noto Sans CJK SC", "WenQuanYi Zen Hei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    full_tr = training_full_attn_mask()
    lin_tr = training_linear_visibility()

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6))
    draw(axes[0], full_tr, f"TRAIN | full_attention (8 of 32 layers)\nblock_diff_mask, 2n={2*N}, B={BLOCK}", split=N)
    draw(axes[1], lin_tr, f"TRAIN | linear_attention (24 of 32 layers)\npadding mask only -> causal recurrence", split=N)
    draw_diff(axes[2], full_tr, lin_tr, split=N)
    fig.suptitle("TRAINING: packed sequence [ xt (0..n-1) ; x0 (n..2n-1) ]   red = xt/x0 boundary, grey = block boundary", fontsize=11)
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    train_path = os.path.join(args.outdir, "bd3lm_mask_training.png")
    fig.savefig(train_path, dpi=170, bbox_inches="tight")

    full_inf = inference_full_attn_mask()
    lin_inf = inference_linear_visibility()
    fig2, axes2 = plt.subplots(1, 3, figsize=(15, 5.6))
    draw(axes2[0], full_inf, f"INFER | full_attention\nblock-causal + bidirectional inside block, n={N}, B={BLOCK}")
    draw(axes2[1], lin_inf, f"INFER | linear_attention\nmask=None -> causal recurrence")
    draw_diff(axes2[2], full_inf, lin_inf)
    fig2.suptitle("INFERENCE: no packing, block-by-block forward with cache; current block holds the tokens being denoised", fontsize=11)
    fig2.tight_layout(rect=(0, 0.02, 1, 0.94))
    infer_path = os.path.join(args.outdir, "bd3lm_mask_inference.png")
    fig2.savefig(infer_path, dpi=170, bbox_inches="tight")

    print(train_path)
    print(infer_path)
    print()
    print("训练侧 full 可见 cell:", int(full_tr.sum()), " linear 可见 cell:", int(lin_tr.sum()))
    print("linear 丢失(full有linear无):", int((full_tr & ~lin_tr).sum()))
    print("linear 多看(full无linear有):", int((~full_tr & lin_tr).sum()))
    # xt 行里，能看到 x0 前序块的 cell 数（BD3-LM 的条件通路）
    xt_rows = slice(0, N)
    x0_cols = slice(N, 2 * N)
    print("xt→x0 条件通路 cell, full:", int(full_tr[xt_rows, x0_cols].sum()),
          " linear:", int(lin_tr[xt_rows, x0_cols].sum()))


if __name__ == "__main__":
    main()
