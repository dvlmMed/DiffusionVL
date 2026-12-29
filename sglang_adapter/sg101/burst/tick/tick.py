"""Private full-graph BD3 tick. Only one current block; no cross-request state."""
import os
import torch


def initialize(r):
    r.dvl_tick = False
    if os.getenv('DVLM_TICK') != '1':
        return
    cfg = r.dllm_config
    if not (cfg and cfg.block_size == 8 and cfg.first_done_first_out_mode
            and not cfg.confirm_fuse and not cfg.requires_separate_context_encoding
            and cfg.algorithm_config.get('mode', 'threshold') == 'threshold'
            and r.pp_size == 1 and not os.getenv('DVLM_DEBUG_COMMIT')
            and not os.getenv('DVLM_OP_HEAD9') and not os.getenv('DVLM_OP_PACK')):
        raise RuntimeError('Expected plain single-GPU W8 FDFO without fusion')
    r.dvl_k = int(os.environ['DVLM_FDFO_STEPS'])
    r.dvl_threshold = cfg.algorithm_config['threshold']
    if (r.dvl_k, r.dvl_threshold) not in ((9, 1.0), (3, 0.9), (2, 0.9)):
        raise RuntimeError('Unsupported burst / threshold')
    r.dvl_tick = True
    r.dvl_prompt = torch.ones((r.max_bs, 8), dtype=torch.bool, device=r.device)
    r.dvl_done = torch.zeros(r.max_bs, dtype=torch.bool, device=r.device)


def update(ids, prompt, done, logits, mask_id, threshold):
    # Same operations and dtype for top-token probability as _step_blocks.
    # done must refer to the FORWARD INPUT, never to the newly sampled IDs.
    ids = ids.view(-1, 8)
    pending = (ids == mask_id) & ~prompt
    done.copy_(~pending.any(1))
    z = logits.view(*ids.shape, -1)
    x = z.argmax(-1)
    conf = z.softmax(-1).gather(-1, x.unsqueeze(-1)).squeeze(-1)
    conf = conf.masked_fill(~pending, -float('inf'))
    best = conf.argmax(1, keepdim=True)
    sel = torch.arange(8, device=ids.device)[None, :] == best
    if threshold != 1.0:
        high = conf > threshold
        sel = torch.where(high.any(1, keepdim=True), high, sel)
    ids.copy_(torch.where(sel & pending, x, ids))


def capture_tail(r, fb, out, bs):
    if not r.dvl_tick:
        return
    if fb.input_ids.numel() != bs * 8 or fb.input_ids.data_ptr() != r.buffers.input_ids.data_ptr():
        raise RuntimeError('Nonstationary tick input buffer')
    update(fb.input_ids, r.dvl_prompt[:bs], r.dvl_done[:bs], out.full_logits,
           r.dllm_config.mask_id, r.dvl_threshold)


def replay(r, fb):
    if not r.dvl_tick:
        return r.backend.replay(r._replay_graph_key, fb)
    from sglang.srt.model_executor.runner_backend_utils.replay_hooks import has_replay_hooks
    n = fb.batch_size
    if (not fb.forward_mode.is_dllm_extend() or r.raw_num_token != 8 * n or n > r.max_bs
            or r.backend.__class__.__name__ != 'FullCudaGraphBackend' or has_replay_hooks()
            or getattr(fb, '_dvl_requested', None) != (r.dvl_k, r.dvl_threshold, r.dllm_config.mask_id)):
        raise RuntimeError('Unsupported graph replay or unpaired LowConfidence overlay')
    r.dvl_prompt.fill_(True)  # No changes to padded rows or literal prompt masks.
    if fb.dllm_prompt_mask is None:
        r.dvl_prompt[:n].zero_()
    else:
        r.dvl_prompt[:n].copy_(fb.dllm_prompt_mask.view(n, 8))
    # Static positions, cache locations, attention metadata and shape key.
    for _ in range(r.dvl_k):
        output = r.backend.replay(r._replay_graph_key, fb)
    fb.input_ids.copy_(r.buffers.input_ids[:n * 8])
    fb._dvl_done = r.dvl_done[:n]
    return output


def dispatch(algo, runner, fb):
    n = fb.batch_size
    fb._dvl_requested = (algo._dvl_steps, algo.threshold, algo.mask_id)
    fb._dvl_done = None
    result = runner.forward(fb, pp_proxy_tensors=None)
    if not result.can_run_graph or fb._dvl_done is None:
        raise RuntimeError('Tick path requires the matching full graph; refuse stale output')
    if not getattr(algo, '_dvl_logged', False):
        print('DVLM_TICK_ACTIVE', *fb._dvl_requested, flush=True)
        algo._dvl_logged = True
    ids = fb.input_ids.view(n, 8)
    packed = torch.cat((ids, fb._dvl_done[:, None].to(ids.dtype)), dim=1).tolist()
    accepted = [8 if row.pop() else 0 for row in packed]
    return result.logits_output, packed, accepted, [None] * n, result.can_run_graph
