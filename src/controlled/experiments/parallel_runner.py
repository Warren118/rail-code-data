"""
experiments/parallel_runner.py — 并发实验加速层

原理：
  各实验文件内部是串行的（for rep in repeats: for day in days: await ...）。
  本模块在外层把"独立的 repeat 批次"并发执行，不修改任何实验文件的内部逻辑。

  并发维度：
    - 不同 repeat 之间完全独立 → 可以并发
    - 不同 anchor 条件之间完全独立 → 可以并发
    - 同一 day 内不同 agent pair 之间独立 → 可以并发（谈判无序）
    - 同一 negotiation 内的 proposer/responder 轮次 → 必须串行（依赖上一步）

  加速策略：
    把 num_repeats 拆分成若干"mini-batch"，每个 mini-batch 并发跑，
    batch 之间串行（控制并发数，避免触发 rate limit）。

  实际加速比：
    - OpenAI API rate limit: ~500 RPM（requests per minute）
    - 并发数 = 4（4个 repeat 同时跑）→ 加速约 3~4×
    - 全量实验从 ~11h → ~3h

  使用方式：
    直接替换 run_block1.py 中的 EXPERIMENT_RUNNERS，其余不变。
    或者单独使用 run_parallel() 函数。
"""

from __future__ import annotations

import asyncio
import logging
import math
from typing import Any, Callable, Dict, List, Optional

from core import (
    BiasType, MASCondition, Topology,
    ConditionResult,
)

logger = logging.getLogger(__name__)

# 并发控制：同时跑多少个独立 repeat
# 4 是保守值，不会触发大多数 LLM API 的 rate limit
# 如果 API 限制宽松（如本地 Ollama），可以改到 8
DEFAULT_CONCURRENCY = 4


async def _run_single_repeat(
    runner_fn: Callable,
    condition: MASCondition,
    topology:  Optional[Topology],
    num_rounds: int,
    num_agents: int,
    model:     Optional[str],
    repeat_id: int,
    **extra_kwargs,
) -> ConditionResult:
    """
    运行单次 repeat（num_repeats=1），返回 ConditionResult。
    这是并发的基本单元。
    """
    result = await runner_fn(
        condition=condition,
        topology=topology,
        num_rounds=num_rounds,
        num_agents=num_agents,
        num_repeats=1,       # 每次只跑 1 repeat
        model=model,
        **extra_kwargs,
    )
    # 标记 repeat_id（便于调试和追踪）
    for r in result.rounds:
        if r.extra is None:
            r.extra = {}
        r.extra["global_repeat_id"] = repeat_id
    return result


def _merge_results(results: List[ConditionResult]) -> ConditionResult:
    """把多个单次 repeat 的结果合并成一个 ConditionResult"""
    if not results:
        raise ValueError("No results to merge")
    merged = ConditionResult(
        bias_type = results[0].bias_type,
        condition = results[0].condition,
        topology  = results[0].topology,
        model     = results[0].model,
    )
    for r in results:
        merged.rounds.extend(r.rounds)
    return merged


async def run_parallel(
    runner_fn:   Callable,
    condition:   MASCondition,
    topology:    Optional[Topology],
    num_rounds:  int,
    num_agents:  int,
    num_repeats: int,
    model:       Optional[str],
    concurrency: int = DEFAULT_CONCURRENCY,
    **extra_kwargs,
) -> ConditionResult:
    """
    并发版条件运行器。

    把 num_repeats 分批执行，每批 concurrency 个并发，
    批次之间串行（避免超过 API rate limit）。

    Parameters
    ----------
    runner_fn   : 原始的条件运行函数（如 run_anchoring_condition）
    concurrency : 每批并发的 repeat 数量（默认 4）
    extra_kwargs: 透传给 runner_fn 的额外参数
    """
    semaphore = asyncio.Semaphore(concurrency)

    async def _bounded_run(rep_id: int) -> ConditionResult:
        async with semaphore:
            logger.debug(f"  [parallel] Starting repeat {rep_id+1}/{num_repeats}")
            return await _run_single_repeat(
                runner_fn=runner_fn,
                condition=condition,
                topology=topology,
                num_rounds=num_rounds,
                num_agents=num_agents,
                model=model,
                repeat_id=rep_id,
                **extra_kwargs,
            )

    # 所有 repeat 并发提交，Semaphore 控制实际并发数
    tasks = [_bounded_run(i) for i in range(num_repeats)]
    results = await asyncio.gather(*tasks, return_exceptions=False)

    return _merge_results(list(results))


# ══════════════════════════════════════════════════════════════════
# 各偏差的并发运行器（直接替换 EXPERIMENT_RUNNERS 中的对应项）
# ══════════════════════════════════════════════════════════════════

def make_parallel_runner(original_runner: Callable, concurrency: int = DEFAULT_CONCURRENCY):
    """
    把任意条件运行器包装成并发版本。

    用法：
        from experiments.parallel_runner import make_parallel_runner
        from experiments.anchoring_experiment import run_anchoring_condition

        run_anchoring_parallel = make_parallel_runner(run_anchoring_condition)
        result = await run_anchoring_parallel(condition=..., ...)
    """
    async def parallel_wrapper(
        condition:   MASCondition,
        topology:    Optional[Topology] = None,
        num_rounds:  int = 5,
        num_agents:  int = 4,
        num_repeats: int = 3,
        model:       Optional[str] = None,
        **kwargs,
    ) -> ConditionResult:
        return await run_parallel(
            runner_fn=original_runner,
            condition=condition,
            topology=topology,
            num_rounds=num_rounds,
            num_agents=num_agents,
            num_repeats=num_repeats,
            model=model,
            concurrency=concurrency,
            **kwargs,
        )

    parallel_wrapper.__name__ = f"{original_runner.__name__}_parallel"
    return parallel_wrapper


# ══════════════════════════════════════════════════════════════════
# 预构建的并发运行器（直接导入使用）
# ══════════════════════════════════════════════════════════════════

from experiments.anchoring_experiment     import run_anchoring_condition
from experiments.fairness_experiment      import run_fairness_condition
from experiments.herding_experiment       import run_herding_condition
from experiments.loss_aversion_experiment import run_loss_aversion_condition

run_anchoring_parallel     = make_parallel_runner(run_anchoring_condition,     concurrency=DEFAULT_CONCURRENCY)
run_fairness_parallel      = make_parallel_runner(run_fairness_condition,      concurrency=DEFAULT_CONCURRENCY)
run_herding_parallel       = make_parallel_runner(run_herding_condition,       concurrency=DEFAULT_CONCURRENCY)
run_loss_aversion_parallel = make_parallel_runner(run_loss_aversion_condition, concurrency=DEFAULT_CONCURRENCY)

PARALLEL_RUNNERS = {
    BiasType.ANCHORING:     run_anchoring_parallel,
    BiasType.FAIRNESS:      run_fairness_parallel,
    BiasType.HERDING:       run_herding_parallel,
    BiasType.LOSS_AVERSION: run_loss_aversion_parallel,
}
