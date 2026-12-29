# SPDX-License-Identifier: Apache-2.0
"""openPangu-VL vision tower, ported for SGLang.

This mirrors `train/llava/model/openpangu_remote/modeling_openpangu_vl.py` from
the DiffusionVL repository (Apache-2.0) with the parameter names kept identical,
so the checkpoint's ``model.vision_tower.vision_tower.*`` tensors load verbatim
once the prefix is stripped.

Structure:

    patches (N, C*P*P, raw 0-255)
      -> conv3d patch embed (T=2, P=14)
      -> merge-unit window permutation (`get_window_index`)
      -> 26 blocks: RMSNorm pre-norm, MHA over cu_seqlens segments (window
         attention everywhere except the full-attention blocks [5,12,19,25]),
         GELU MLP.  2D rotary position embedding.
      -> capture blocks 23 and 25 through `final_layernorm`
      -> merger.1 / merger.0 (2x2 spatial merge, 1536*4 -> 6144 -> 3584)
      -> sum, inverse window permutation

The tower runs once per image, so it stays plain PyTorch (no paged attention).
"""
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn


class OpenPanguRMSNorm(nn.Module):
    """T5-style RMS norm: ``weight * x / sqrt(mean(x^2) + eps)``."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        x = hidden_states.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * x.to(input_dtype)


class OpenPanguVisionPatchEmbed(nn.Module):
    def __init__(
        self,
        patch_size: int = 14,
        temporal_patch_size: int = 2,
        in_channels: int = 3,
        embed_dim: int = 1536,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        kernel_size = [temporal_patch_size, patch_size, patch_size]
        self.proj = nn.Conv3d(
            in_channels, embed_dim, kernel_size=kernel_size, stride=kernel_size, bias=False
        )
        self.input_size = self.patch_size * self.patch_size * in_channels * self.temporal_patch_size

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # The processor packs temporal_patch_size=1 patches (C*P*P); duplicate
        # the channel planes across the temporal axis, exactly as upstream.
        if hidden_states.shape[-1] != self.input_size:
            hidden_states = torch.cat(
                [
                    hidden_states.reshape(-1, self.patch_size * self.patch_size),
                    hidden_states.reshape(-1, self.patch_size * self.patch_size),
                ],
                dim=-1,
            ).reshape(-1, self.input_size)
        target_dtype = self.proj.weight.dtype
        hidden_states = hidden_states.view(
            -1, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size
        )
        hidden_states = self.proj(hidden_states.to(dtype=target_dtype)).view(-1, self.embed_dim)
        return hidden_states


class OpenPanguVLPatchMerger(nn.Module):
    def __init__(self, dim: int, context_dim: int, spatial_merge_size: int = 2) -> None:
        super().__init__()
        self.hidden_size = context_dim * (spatial_merge_size ** 2)
        self.ln_q = OpenPanguRMSNorm(context_dim, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.GELU(),
            nn.Linear(self.hidden_size, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.ln_q(x).view(-1, self.hidden_size))


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_vision(q, k, cos, sin):
    orig_q, orig_k = q.dtype, k.dtype
    q, k = q.float(), k.float()
    cos, sin = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed.to(orig_q), k_embed.to(orig_k)


class OpenPanguVLVisionAttention(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.dim = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = self.dim // self.num_heads
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=True)
        self.proj = nn.Linear(self.dim, self.dim)
        self.scaling = self.head_dim ** -0.5

    def forward(self, hidden_states, mask, position_embeddings):
        seq_length = hidden_states.shape[0]
        q, k, v = (
            self.qkv(hidden_states)
            .reshape(seq_length, 3, self.num_heads, -1)
            .permute(1, 0, 2, 3)
            .unbind(0)
        )
        cos, sin = position_embeddings
        q, k = _apply_rotary_vision(q, k, cos, sin)

        # (S, H, D) -> (H, S, D) for SDPA with a single batch.
        out = F.scaled_dot_product_attention(
            q.transpose(0, 1),
            k.transpose(0, 1),
            v.transpose(0, 1),
            attn_mask=mask,
            dropout_p=0.0,
            scale=self.scaling,
        )
        return self.proj(out.transpose(0, 1).reshape(seq_length, -1).contiguous())


class OpenPanguVLMLP(nn.Module):
    """GELU MLP (up -> act -> down); the vision config's hidden_act is gelu."""

    def __init__(self, config, bias: bool = True):
        super().__init__()
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=bias)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=bias)
        self.act_fn = nn.GELU()

    def forward(self, hidden_state):
        return self.down_proj(self.act_fn(self.up_proj(hidden_state)))


class OpenPanguVLVisionBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.norm1 = OpenPanguRMSNorm(config.hidden_size, eps=1e-6)
        self.norm2 = OpenPanguRMSNorm(config.hidden_size, eps=1e-6)
        self.attn = OpenPanguVLVisionAttention(config=config)
        self.mlp = OpenPanguVLMLP(config, bias=True)

    def forward(self, hidden_states, mask, position_embeddings):
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states), mask, position_embeddings
        )
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


class OpenPanguVisionTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_size = config.patch_size
        self.fullatt_block_indexes = list(config.fullatt_block_indexes)
        self.window_size = config.window_size
        self.spatial_merge_unit = self.spatial_merge_size * self.spatial_merge_size

        self.patch_embed = OpenPanguVisionPatchEmbed(
            patch_size=config.patch_size,
            temporal_patch_size=config.temporal_patch_size,
            in_channels=config.in_channels,
            embed_dim=config.hidden_size,
        )
        head_dim = config.hidden_size // config.num_heads
        self.rotary_dim = head_dim // 2  # inv_freq entries per axis grid
        self.rope_theta = 10000.0

        self.blocks = nn.ModuleList(
            [OpenPanguVLVisionBlock(config) for _ in range(config.depth)]
        )
        # select_layer = [-1, -3] upstream; merger[0] takes the last block and
        # merger[1] the one three blocks earlier.
        self.take_indices = [config.depth - 3, config.depth - 1]
        self.merger = nn.ModuleList(
            [
                OpenPanguVLPatchMerger(
                    dim=config.out_hidden_size,
                    context_dim=config.hidden_size,
                    spatial_merge_size=config.spatial_merge_size,
                )
                for _ in range(2)
            ]
        )
        self.final_layernorm = OpenPanguRMSNorm(config.hidden_size, eps=1e-6)

    # -- rotary ---------------------------------------------------------
    def _rotary_full(self, seqlen: int, device) -> torch.Tensor:
        # (max_grid, rotary_dim//2): arange(0, dim, 2) gives dim//2 entries per
        # axis, so the pair of axes together fill head_dim//2 channels.
        # Keep float32 to match the HF vision rotary embedding; cos/sin are
        # applied in float32 inside _apply_rotary_vision.
        dim = self.rotary_dim
        inv_freq = 1.0 / (
            self.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
        )
        seq = torch.arange(seqlen, device=device, dtype=torch.float32)
        return torch.outer(seq, inv_freq)

    def rot_pos_emb(self, grid_thw: torch.Tensor) -> torch.Tensor:
        pos_ids = []
        m = self.spatial_merge_size
        device = grid_thw.device
        for t, h, w in grid_thw.tolist():
            hpos_ids = torch.arange(h, device=device).unsqueeze(1).expand(-1, w)
            hpos_ids = hpos_ids.reshape(h // m, m, w // m, m).permute(0, 2, 1, 3).flatten()
            wpos_ids = torch.arange(w, device=device).unsqueeze(0).expand(h, -1)
            wpos_ids = wpos_ids.reshape(h // m, m, w // m, m).permute(0, 2, 1, 3).flatten()
            pos_ids.append(torch.stack([hpos_ids, wpos_ids], dim=-1).repeat(t, 1))
        pos_ids = torch.cat(pos_ids, dim=0)
        max_grid_size = int(grid_thw[:, 1:].max())
        rotary_full = self._rotary_full(max_grid_size, pos_ids.device)
        return rotary_full[pos_ids].flatten(1)

    # -- window packing -------------------------------------------------
    def get_window_index(self, grid_thw: torch.Tensor):
        window_index: List[torch.Tensor] = []
        cu_window_seqlens: List[int] = [0]
        window_index_id = 0
        m = self.spatial_merge_size
        vit_merger_window_size = self.window_size // m // self.patch_size

        for grid_t, grid_h, grid_w in grid_thw.tolist():
            llm_grid_h, llm_grid_w = grid_h // m, grid_w // m
            index = torch.arange(grid_t * llm_grid_h * llm_grid_w).reshape(
                grid_t, llm_grid_h, llm_grid_w
            )
            pad_h = vit_merger_window_size - llm_grid_h % vit_merger_window_size
            pad_w = vit_merger_window_size - llm_grid_w % vit_merger_window_size
            num_windows_h = (llm_grid_h + pad_h) // vit_merger_window_size
            num_windows_w = (llm_grid_w + pad_w) // vit_merger_window_size
            index_padded = F.pad(index, (0, pad_w, 0, pad_h), "constant", -100)
            index_padded = index_padded.reshape(
                grid_t, num_windows_h, vit_merger_window_size,
                num_windows_w, vit_merger_window_size,
            )
            index_padded = index_padded.permute(0, 1, 3, 2, 4).reshape(
                grid_t, num_windows_h * num_windows_w, vit_merger_window_size,
                vit_merger_window_size,
            )
            seqlens = (index_padded != -100).sum([2, 3]).reshape(-1)
            index_padded = index_padded.reshape(-1)
            index_new = index_padded[index_padded != -100]
            window_index.append(index_new + window_index_id)
            cu_seqlens_tmp = (
                seqlens.cumsum(0) * self.spatial_merge_unit + cu_window_seqlens[-1]
            )
            cu_window_seqlens.extend(cu_seqlens_tmp.tolist())
            window_index_id += grid_t * llm_grid_h * llm_grid_w

        return torch.cat(window_index, dim=0), cu_window_seqlens

    @staticmethod
    def _segment_mask(cu_seqlens: torch.Tensor, seq_len: int, device) -> torch.Tensor:
        """Block-diagonal boolean mask: True where a token may attend."""
        mask = torch.zeros(seq_len, seq_len, dtype=torch.bool, device=device)
        bounds = cu_seqlens.tolist()
        for start, end in zip(bounds[:-1], bounds[1:]):
            if end > start:
                mask[start:end, start:end] = True
        return mask

    def forward(self, hidden_states: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        hidden_states = self.patch_embed(hidden_states)
        rotary_pos_emb = self.rot_pos_emb(grid_thw)
        window_index, cu_window_seqlens = self.get_window_index(grid_thw)
        cu_window_seqlens = torch.tensor(
            cu_window_seqlens, device=hidden_states.device, dtype=torch.int32
        )
        cu_window_seqlens = torch.unique_consecutive(cu_window_seqlens)

        seq_len, _ = hidden_states.size()
        window_index = window_index.to(hidden_states.device)
        hidden_states = hidden_states.reshape(
            seq_len // self.spatial_merge_unit, self.spatial_merge_unit, -1
        )
        hidden_states = hidden_states[window_index, :, :].reshape(seq_len, -1)
        rotary_pos_emb = rotary_pos_emb.reshape(
            seq_len // self.spatial_merge_unit, self.spatial_merge_unit, -1
        )
        rotary_pos_emb = rotary_pos_emb[window_index, :, :].reshape(seq_len, -1)
        emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
        position_embeddings = (emb.cos(), emb.sin())

        cu_seqlens = torch.repeat_interleave(
            grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]
        ).cumsum(dim=0, dtype=torch.int32)
        cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)

        # Masks depend only on the segment layout; build each distinct one once.
        mask_cache = {}

        def mask_for(bounds: torch.Tensor):
            key = tuple(bounds.tolist())
            if key not in mask_cache:
                mask_cache[key] = self._segment_mask(bounds, seq_len, hidden_states.device)
            return mask_cache[key]

        intermediates = []
        for layer_num, blk in enumerate(self.blocks):
            bounds = cu_seqlens if layer_num in self.fullatt_block_indexes else cu_window_seqlens
            hidden_states = blk(hidden_states, mask_for(bounds), position_embeddings)
            if layer_num in self.take_indices:
                intermediates.append(self.final_layernorm(hidden_states))

        # merger[0] <- last block, merger[1] <- the one three blocks earlier.
        merged = self.merger[0](intermediates[-1]) + self.merger[1](intermediates[-2])
        reverse_indices = torch.argsort(window_index)
        return merged[reverse_indices, :]
