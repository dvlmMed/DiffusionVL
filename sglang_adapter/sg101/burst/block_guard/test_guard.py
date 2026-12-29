"""抽取安装版及独立覆盖中的预算函数，验证完整块保护，不初始化 GPU。"""
import ast
import os
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

REL = 'sglang/srt/managers/scheduler_components/prefill_admission.py'


def budget_function(path):
    tree = ast.parse(path.read_text())
    fn = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
              and node.name == '_get_dllm_remain_tokens')
    namespace = {}
    exec('from __future__ import annotations\n' + ast.unparse(fn), namespace)
    return namespace[fn.name]


def adder(prefill, priced, fused, fdfo, separate, remaining, cap):
    cfg = NS(requires_separate_context_encoding=separate, confirm_fuse=fused,
             first_done_first_out_mode=fdfo)
    return NS(
        rem_total_tokens=remaining, rem_dllm_tokens=cap, dllm_config=cfg,
        dllm_block_size=8, memory_budget=NS(prices_by_demand=priced),
        _dllm_canvas_limit=lambda req: 1024 if prefill and not separate else 0,
        _get_dllm_remain_tokens_by_demand=lambda *args, **kwargs: 8,
        can_run_list=[], _dvl_block_guard_logged=True,
        cur_rem_tokens=16384, page_size=1, is_hybrid_swa=False,
    )


def main():
    original = budget_function(Path(os.environ['S']).parent / REL)
    guarded = budget_function(Path('lib_guarded') / REL)
    count = 0
    for flags in product((True, False), repeat=5):
        prefill, priced, fused, fdfo, separate = flags
        req = NS(is_dllm_prefill=lambda: prefill)
        for rem, cap in product((-100, 0, 1, 3, 7, 8, 9, 1024, 65535),
                                (0, 1, 7, 8, 16, 1008, 390000)):
            state = adder(*flags, rem, cap)
            old, new = original(state, req), guarded(state, req)
            if fdfo and not (prefill or priced or fused or separate):
                assert new == (8 if cap >= 8 and (rem <= 0 or rem >= 8) else 0)
                if rem <= 0 and cap == 390000:
                    assert old == 390000 and new == 8
            else:
                assert old == new
            count += 1
    # 384 行中，模拟最后五行有未对齐的提示尾部，共 21 个额外 token。
    req = NS(is_dllm_prefill=lambda: False)
    state = adder(False, False, False, True, False, -560, 390184)
    def tokens(fn):
        return 379 * 8 + sum(min(8 + tail, fn(state, req)) for tail in (1, 3, 4, 6, 7))
    assert tokens(original) == 3093 and tokens(guarded) == 3072
    print('PASS', count, 'admission cases and simulated 384-row tail')


if __name__ == '__main__':
    main()
