# coding=utf-8
# Copyright 2025 The HustVL Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0.
"""Cache snapshot/restore utilities for hybrid (linear + full) attention models.

During BD3-LM block-diffusion denoising, each denoising step evaluates the
same block without committing its cache state. Full-attention layers support
store_kv=False (read cache without writing), but linear-attention layers
(Gated DeltaNet) write unconditionally when cache_params is not None.

These utilities snapshot/restore the linear layers' recurrent state (including
the `has_previous_state` flag that selects the prefill vs. continuation branch
inside the Gated DeltaNet kernel) and crop the full-attention layers' KV caches
back to their pre-block lengths.
"""

import torch


def _cache_layers(cache):
    """Return the per-layer cache objects, tolerating attribute renames."""
    layers = getattr(cache, "layers", None)
    if layers is None:
        layers = getattr(cache, "_layers", None)
    return layers


def _clone_states(states):
    """Clone a conv/recurrent state container into a plain dict[int, Tensor|None]."""
    if isinstance(states, dict):
        return {idx: (t.clone() if t is not None else None) for idx, t in states.items()}
    if isinstance(states, torch.Tensor):
        return {0: states.clone()}
    return {0: None}


def _copy_flags(flags):
    return dict(flags) if isinstance(flags, dict) else flags


def _restore_states(layer, attr, snap):
    """Mirror `snap` back into `layer.<attr>`.

    In-place copy_ is preferred so cudagraph static addresses survive, but the
    kernel may have replaced a state with a differently shaped tensor (e.g. the
    record_past path grows conv_states), so fall back to assignment.
    """
    states = getattr(layer, attr)
    if isinstance(states, dict):
        for idx, snap_t in snap.items():
            cur = states.get(idx)
            if snap_t is None:
                states[idx] = None
            elif cur is not None and cur.shape == snap_t.shape:
                cur.copy_(snap_t)
            else:
                states[idx] = snap_t.clone()
    elif isinstance(states, torch.Tensor):
        snap_t = snap.get(0)
        if snap_t is None:
            setattr(layer, attr, None)
        elif states.shape == snap_t.shape:
            states.copy_(snap_t)
        else:
            setattr(layer, attr, snap_t.clone())


def snapshot_linear_cache(cache):
    """Snapshot the full recurrent state of all linear-attention layers.

    Besides conv_states/recurrent_states this also captures the bookkeeping
    flags (`is_*_initialized`, `has_previous_state`, `conv_kernel_size`), which
    the Gated DeltaNet forward mutates and branches on. Missing any of them
    makes a restored step read state left over from the previous denoising step.
    """
    from transformers.cache_utils import LinearAttentionCacheLayerMixin
    snapshot = {}
    layers = _cache_layers(cache)
    if layers is None:
        return snapshot
    for idx, layer in enumerate(layers):
        if not isinstance(layer, LinearAttentionCacheLayerMixin):
            continue
        snapshot[idx] = {
            "conv_states": _clone_states(layer.conv_states),
            "recurrent_states": _clone_states(layer.recurrent_states),
            "is_conv_states_initialized": _copy_flags(layer.is_conv_states_initialized),
            "is_recurrent_states_initialized": _copy_flags(layer.is_recurrent_states_initialized),
            "has_previous_state": _copy_flags(getattr(layer, "has_previous_state", None)),
            "conv_kernel_size": _copy_flags(getattr(layer, "conv_kernel_size", None)),
        }
    return snapshot


def restore_linear_cache(cache, snapshot):
    """Restore linear-attention layers to a state captured by snapshot_linear_cache."""
    layers = _cache_layers(cache)
    if layers is None:
        return
    for idx, state in snapshot.items():
        layer = layers[idx]
        _restore_states(layer, "conv_states", state["conv_states"])
        _restore_states(layer, "recurrent_states", state["recurrent_states"])
        layer.is_conv_states_initialized = _copy_flags(state["is_conv_states_initialized"])
        layer.is_recurrent_states_initialized = _copy_flags(state["is_recurrent_states_initialized"])
        if state["has_previous_state"] is not None:
            layer.has_previous_state = _copy_flags(state["has_previous_state"])
        if state["conv_kernel_size"] is not None:
            layer.conv_kernel_size = _copy_flags(state["conv_kernel_size"])


def snapshot_full_attn_cache_seq_len(cache):
    """Record the KV-cache sequence length of all full-attention layers."""
    lengths = {}
    layers = _cache_layers(cache)
    if layers is None:
        return lengths
    for idx, layer in enumerate(layers):
        if not hasattr(layer, "keys"):
            continue
        lengths[idx] = layer.get_seq_length() if hasattr(layer, "get_seq_length") else 0
    return lengths


def crop_full_attn_cache(cache, lengths):
    """Crop full-attention KV caches back to recorded lengths.

    Slicing is done here rather than through `layer.crop`, whose `max_length`
    argument treats non-positive values as "remove N tokens" (so target 0 would
    be a no-op) and which raises on layers that mix linear and full attention.
    """
    layers = _cache_layers(cache)
    if layers is None:
        return
    for idx, target_len in lengths.items():
        layer = layers[idx]
        cur_len = layer.get_seq_length() if hasattr(layer, "get_seq_length") else 0
        if cur_len <= target_len:
            continue
        keys = getattr(layer, "keys", None)
        if keys is None:
            continue
        layer.keys = keys[..., :target_len, :]
        layer.values = layer.values[..., :target_len, :]
        if hasattr(layer, "cumulative_length"):
            layer.cumulative_length = target_len
