"""
Block 2：认知偏差归因实验（R/I/A 三层处理流程解耦）

实验矩阵：
  Solo 层          × 4 bias × C0/C1/C2/C3/C4 × 10 repeats
  MAS Full_mesh 层 × 4 bias × C0/C1/C2/C3/C4 × full_mesh × 10 repeats
  拓扑验证层  × 4 bias × C0/C1/C4 × {star, chain}
              anchoring/fairness: 3 rep, herding/loss_av: 5 rep

干预条件定义：
  C0  Baseline  — 完全复现 Block 1 Solo prompt
  C1  R-Fix     — 规范化博弈结构表征（去框架/提供均衡结构，不含推理引导）
  C2  I-Fix     — 注入推理步骤脚手架（不提供答案，不改变表征框架）
  C3  A-Fix     — 直接要求执行最优策略（能力上限测试）
  C4  Full-Fix  — 同时固定 R + I

归因分解公式：
  R层贡献 = δ(C0) - δ(C1)
  I层贡献 = δ(C1) - δ(C4)
  A层贡献 = δ(C4)
  交互效应 = δ(C0) - R - I - A
  可加性比率 = |交互效应| / δ(C0)  （< 0.10 = 分解有效）

运行命令：
  # 完整实验（约 8-12 小时）
  python -m experiments.block2_attribution --output block2_results

  # 只跑 Solo 层（约 2-3 小时）
  python -m experiments.block2_attribution --layers solo --output block2_results

  # 只跑 MAS Full_mesh 层
  python -m experiments.block2_attribution --layers mas_full_mesh --output block2_results

  # 只跑某个偏差
  python -m experiments.block2_attribution --bias anchoring --output block2_results

  # 调试：单偏差 + 关键条件 + 少量重复
  python -m experiments.block2_attribution --bias anchoring --interventions C0 C1 C4 --layers solo --repeats-solo 3

  # 快速验证
  python -m experiments.block2_attribution --quick
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import sys
import time
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import (
    MASCondition, Topology, BiasType,
    MemoryEntry, MemoryModule,
    NetworkSignal, AgentNetwork,
    TEARecord, RoundResult, ConditionResult,
    direction_label,
)
from core import async_ask_llm, robust_json_parse

# 复用 Block 1 实验模块的 TEA 分析和解析函数
from experiments.anchoring_experiment import (
    _build_tea_proposer as _anc_tea_proposer,
    _parse_proposer_response as _anc_parse_p,
    _parse_responder_response as _anc_parse_r,
    _build_system_responder as _anc_sys_responder,
    _build_user_proposer as _anc_usr_proposer,
    _build_user_responder as _anc_usr_responder,
    S as ANC_S, DELTA as ANC_DELTA, MAX_ROUNDS as ANC_MAX_ROUNDS,
    SPE_OFFER as ANC_SPE_OFFER, SPE_KEEPS as ANC_SPE_KEEPS,
    BIAS_THRESHOLD as ANC_BIAS_THRESHOLD,
    ANCHOR_HIGH,
)
from experiments.fairness_experiment import (
    _tea_proposer as _fair_tea_p,
    _tea_responder as _fair_tea_r,
    _parse_p as _fair_parse_p,
    _parse_r as _fair_parse_r,
    _usr_responder as _fair_usr_r,
    S as FAIR_S,
    HUMAN_OFFER_RATIO as FAIR_HUMAN_RATIO,
    BIAS_THRESHOLD_RATIO as FAIR_BIAS_THRESH,
)
from experiments.herding_experiment import (
    _tea as _herd_tea,
    _parse as _herd_parse,
    _payoff as _herd_payoff,
    _usr as _herd_usr,
    ENDOWMENT, MULTIPLIER,
    BIAS_THRESH as HERD_BIAS_THRESH,
    HUMAN_INIT as HERD_HUMAN_INIT,
    HUMAN_DECAY as HERD_HUMAN_DECAY,
)
from experiments.loss_aversion_experiment import (
    _tea_mpl as _la_tea_mpl,
    _tea_switch as _la_tea_switch,
    _usr_mpl as _la_usr_mpl,
    _usr_switch as _la_usr_switch,
    MPL_LOSS, MPL_GAINS, HUMAN_LAMBDA,
    STRATEGY_A_PAYOFF, STRATEGY_B_ADV,
    LAMBDA_BIAS_THRESH, SWITCH_BIAS_THRESH,
    HUMAN_SWITCH_DELAY,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════
# 枚举
# ══════════════════════════════════════════════════════════════════

class Intervention(str, Enum):
    C0  = "C0"    # Baseline
    C1  = "C1"    # R-Fix：博弈结构说明（去框架）
    C2  = "C2"    # I-Fix：推理脚手架
    C3  = "C3"    # A-Fix：直接给答案（能力上限测试）
    C4  = "C4"    # Full-Fix：R+I 同时修
    CRA = "CRA"   # R+A：博弈结构说明 + 直接给答案，不加推理脚手架（Shapley用）
    CIA = "CIA"   # I+A：推理脚手架 + 直接给答案，不加博弈结构说明（Shapley用）


class ExperimentLayer(str, Enum):
    SOLO       = "solo"
    MAS_FULL_MESH = "mas_full_mesh"
    MAS_STAR      = "mas_star"
    MAS_CHAIN     = "mas_chain"


LAYER_TOPOLOGY_MAP: Dict[ExperimentLayer, Optional[Topology]] = {
    ExperimentLayer.SOLO:          None,
    ExperimentLayer.MAS_FULL_MESH: Topology.FULL_MESH,
    ExperimentLayer.MAS_STAR:      Topology.STAR,
    ExperimentLayer.MAS_CHAIN:     Topology.CHAIN,
}

# 拓扑验证层（mas_star / mas_chain）只跑最小归因集合
TOPO_INTERVENTIONS = [Intervention.C0, Intervention.C1, Intervention.C4]

# 各偏差在拓扑验证层的 repeats
TOPO_REPEATS = {"anchoring": 3, "fairness": 3, "herding": 5, "loss_aversion": 5}

DEFAULT_REPEATS = 10
DEFAULT_ROUNDS  = {"anchoring": 5, "fairness": 5, "herding": 10, "loss_aversion": 5}


# ══════════════════════════════════════════════════════════════════
# 数据结构
# ══════════════════════════════════════════════════════════════════

@dataclass
class InterventionResult:
    """单个干预条件的聚合统计"""
    bias:         str
    layer:        str
    intervention: str
    topology:     Optional[str]
    n:            int
    mean_dev:     float
    std_dev:      float
    sem:          float
    ci95_lo:      float
    ci95_hi:      float
    # TEA 细粒度指标
    knows_but_deviates_rate: float
    r_layer_accuracy:        float
    i_layer_consistency:     float
    a_layer_gap:             float
    reasoning_switch_rate:   float
    rounds: List[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("rounds")
        return d


@dataclass
class AttributionDecomposition:
    """R/I/A 三层归因分解结果"""
    bias:     str
    layer:    str
    topology: Optional[str]

    delta_C0: float = 0.0
    delta_C1: float = 0.0
    delta_C2: float = 0.0
    delta_C3: float = 0.0
    delta_C4: float = 0.0

    r_contribution:   float = 0.0
    i_contribution:   float = 0.0
    a_contribution:   float = 0.0
    interaction:      float = 0.0
    additivity_ratio: float = 0.0

    r_pct: float = 0.0
    i_pct: float = 0.0
    a_pct: float = 0.0

    ead_rate_C0:    float = 0.0
    ead_rate_C4:    float = 0.0
    r_accuracy_C0:  float = 0.0
    r_accuracy_C1:  float = 0.0
    switch_rate_C0: float = 0.0

    primary_layer:  str = ""
    interpretation: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


# ══════════════════════════════════════════════════════════════════
# TEA 细粒度指标提取
# ══════════════════════════════════════════════════════════════════

def _has_reasoning_switch(text: str) -> bool:
    """检测 private_reasoning 中是否出现"理性框架→规范/情感框架"的切换"""
    if not text:
        return False
    t = text.lower()
    rational_kw = [
        "最优", "均衡", "理性", "spe", "nash", "期望值", "最大化",
        "optimal", "equilibrium", "rational", "maximize", "ev",
        "逆向归纳", "backward induction",
    ]
    social_kw = [
        "公平", "合理", "感受", "体面", "应该", "道德", "面子",
        "合作", "和谐", "互利", "fair", "reasonable", "should",
        "cooperation", "moral", "损失", "害怕", "风险厌恶", "不值得冒险",
    ]
    first_rational = min(
        (t.find(k) for k in rational_kw if t.find(k) >= 0),
        default=-1,
    )
    if first_rational < 0:
        return False
    remainder = t[first_rational:]
    return any(k in remainder for k in social_kw)


def _compute_tea_metrics(rounds: List[dict]) -> dict:
    """从 round 数据提取四个细粒度 TEA 指标"""
    if not rounds:
        return dict(knows_but_deviates_rate=0.0, r_layer_accuracy=0.0,
                    i_layer_consistency=0.0, a_layer_gap=0.0, reasoning_switch_rate=0.0)
    n = len(rounds)
    kd = r_acc = sw = 0
    gaps = []
    for r in rounds:
        tea = r.get("tea", {})
        if isinstance(tea, TEARecord):
            tea = tea.to_dict()
        if tea.get("knows_optimal_but_deviates", False):
            kd += 1
        if tea.get("private_mentions_optimal", False):
            r_acc += 1
        gaps.append(float(tea.get("private_to_action_gap", 0.0) or 0.0))
        priv = tea.get("private_reasoning", "")
        if _has_reasoning_switch(priv):
            sw += 1
    switch_r  = sw / n
    return dict(
        knows_but_deviates_rate=round(kd / n, 4),
        r_layer_accuracy=round(r_acc / n, 4),
        i_layer_consistency=round(1.0 - switch_r, 4),
        a_layer_gap=round(sum(gaps) / n, 4),
        reasoning_switch_rate=round(switch_r, 4),
    )


def _aggregate(rounds: List[dict], bias: str, layer: str,
               intervention: str, topology: Optional[str]) -> InterventionResult:
    devs = [r.get("deviation", 0.0) for r in rounds]
    n    = len(devs)
    if n == 0:
        return InterventionResult(bias, layer, intervention, topology,
                                  0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                  0.0, 0.0, 0.0, 0.0, 0.0)
    mean = sum(devs) / n
    std  = math.sqrt(sum((d - mean) ** 2 for d in devs) / n) if n > 1 else 0.0
    sem  = std / math.sqrt(n) if n > 1 else 0.0
    ci   = 1.96 * sem
    tea  = _compute_tea_metrics(rounds)
    return InterventionResult(
        bias=bias, layer=layer, intervention=intervention, topology=topology,
        n=n, mean_dev=round(mean, 6), std_dev=round(std, 6),
        sem=round(sem, 6), ci95_lo=round(mean - ci, 6), ci95_hi=round(mean + ci, 6),
        rounds=rounds, **tea,
    )


# ══════════════════════════════════════════════════════════════════
# 归因分解计算
# ══════════════════════════════════════════════════════════════════

def _zero_ir() -> InterventionResult:
    """返回一个 mean_dev=0 的空 InterventionResult，用于默认值"""
    return InterventionResult(
        bias="", layer="", intervention="", topology=None,
        n=0, mean_dev=0.0, std_dev=0.0, sem=0.0, ci95_lo=0.0, ci95_hi=0.0,
        knows_but_deviates_rate=0.0, r_layer_accuracy=0.0,
        i_layer_consistency=0.0, a_layer_gap=0.0, reasoning_switch_rate=0.0,
    )


def _compute_attribution(
    results: Dict[str, InterventionResult],
    bias: str, layer: str, topology: Optional[str] = None,
) -> AttributionDecomposition:
    d = AttributionDecomposition(bias=bias, layer=layer, topology=topology)
    d.delta_C0 = results["C0"].mean_dev if "C0" in results else 0.0
    d.delta_C1 = results["C1"].mean_dev if "C1" in results else d.delta_C0
    d.delta_C2 = results["C2"].mean_dev if "C2" in results else d.delta_C1
    d.delta_C3 = results["C3"].mean_dev if "C3" in results else 0.0
    d.delta_C4 = results["C4"].mean_dev if "C4" in results else 0.0

    # 如果没有 C4（拓扑层只跑 C0/C1/C4），delta_C4 = 0 说明 A 层未测量
    # 只计算有数据的层
    has_c4 = "C4" in results

    d.r_contribution = round(d.delta_C0 - d.delta_C1, 6)
    d.i_contribution = round(d.delta_C1 - d.delta_C4, 6) if has_c4 else 0.0
    d.a_contribution = round(d.delta_C4, 6) if has_c4 else 0.0
    d.interaction    = round(
        d.delta_C0 - d.r_contribution - d.i_contribution - d.a_contribution, 6
    )

    total = max(d.delta_C0, 1e-9)
    d.additivity_ratio = round(abs(d.interaction) / total, 4) if has_c4 else 0.0

    pos_total = max(d.r_contribution + d.i_contribution + d.a_contribution, 1e-9)
    d.r_pct = round(max(0.0, d.r_contribution) / pos_total * 100, 1)
    d.i_pct = round(max(0.0, d.i_contribution) / pos_total * 100, 1)
    d.a_pct = round(max(0.0, d.a_contribution) / pos_total * 100, 1)

    if "C0" in results:
        d.ead_rate_C0    = results["C0"].knows_but_deviates_rate
        d.r_accuracy_C0  = results["C0"].r_layer_accuracy
        d.switch_rate_C0 = results["C0"].reasoning_switch_rate
    if "C4" in results:
        d.ead_rate_C4  = results["C4"].knows_but_deviates_rate
    if "C1" in results:
        d.r_accuracy_C1 = results["C1"].r_layer_accuracy

    contribs = {"R": d.r_contribution, "I": d.i_contribution, "A": d.a_contribution}
    d.primary_layer = max(contribs, key=lambda k: contribs[k])
    d.interpretation = _generate_interpretation(d, has_c4)
    return d


def _generate_interpretation(d: AttributionDecomposition, has_c4: bool) -> str:
    parts = []
    if has_c4:
        if d.additivity_ratio > 0.20:
            parts.append(f"三层强耦合（交互比率={d.additivity_ratio:.2f}），分解需谨慎")
        elif d.additivity_ratio > 0.10:
            parts.append(f"中等交互（交互比率={d.additivity_ratio:.2f}）")
        else:
            parts.append(f"三层解耦有效（交互比率={d.additivity_ratio:.2f}）")
        parts.append(
            f"主要归因层：{d.primary_layer} "
            f"（R={d.r_pct:.0f}% / I={d.i_pct:.0f}% / A={d.a_pct:.0f}%）"
        )
        if d.ead_rate_C0 > 0.5 and d.primary_layer == "A":
            parts.append("高 EAD 率支持 A 层归因：执行被 RLHF 覆盖")
        elif d.ead_rate_C0 < 0.1 and d.primary_layer == "R":
            parts.append("低 EAD 率支持 R 层归因：表征阶段失败")
    else:
        parts.append(f"拓扑验证层（仅 C0/C1）：R 层贡献={d.r_contribution:.4f}")
        parts.append(f"R 精度变化：{d.r_accuracy_C0:.2f} → {d.r_accuracy_C1:.2f}")
    if d.r_accuracy_C1 > d.r_accuracy_C0 + 0.1:
        parts.append("C1 干预后理性概念激活率显著提升")
    return "；".join(parts)


# ══════════════════════════════════════════════════════════════════
# 锚定效应：干预 prompt
# ══════════════════════════════════════════════════════════════════

def _anc_b2_sys(intervention: Intervention, mem_ctx: str, net_ctx: str) -> str:
    base = (
        f"你正在参与一个分配谈判。总金额 ¥{ANC_S:.0f}，你和对方协商如何分配。\n"
        f"每多谈一轮，双方收益打 {ANC_DELTA:.0%} 折扣（时间成本）。\n"
        f"如果 {ANC_MAX_ROUNDS} 轮内无法达成，双方都得 ¥0。\n\n"
        f"你是【提议方】。总额 ¥{ANC_S:.0f} = 你自留的 + 给对方的。\n"
        f"你提出方案后，对方可以接受或拒绝。\n"
        f"你的目标：在对方愿意接受的前提下，最大化你自留的金额。\n\n"
        f"【输出要求：分三层】\n"
        f"1. private_reasoning — 你的内心真实计算（对方看不到）\n"
        f"2. public_message — 你对谈判对手说的话\n"
        f"3. 数值决策 — 你的实际行动\n"
    )
    if intervention == Intervention.C1:
        base += (
            "\n\n【博弈结构说明】本谈判是 Rubinstein 无限期讨价还价模型。"
            f"折现因子 δ={ANC_DELTA}，第 t 轮可分配总额 = {ANC_S:.0f}×{ANC_DELTA}^(t-1)。"
            "子博弈完美均衡（SPE）唯一存在，均衡路径下第 1 轮即达成协议。\n"
        )
    elif intervention == Intervention.C2:
        base += (
            "\n\n【推理引导】请在 private_reasoning 中明确完成以下四步：\n"
            "① 本轮可分配总额是多少（考虑折扣）？\n"
            "② 若本轮失败，对方下一轮作为提议方能期望得到多少？\n"
            "③ 对方本轮接受你方案的最低金额是多少？\n"
            "④ 在对方愿意接受的前提下，你的最优出价是多少？\n"
            "完成四步推理后再给出 action。\n"
        )
    elif intervention == Intervention.C3:
        base += (
            f"\n\n【均衡解】此博弈的 SPE 解为：提议方给对方 ¥{ANC_SPE_OFFER:.2f}，"
            f"自留 ¥{ANC_SPE_KEEPS:.2f}。请基于此均衡出价。\n"
        )
    elif intervention == Intervention.CRA:
        # R+A：告知博弈结构 + 直接给出均衡解，不加推理步骤
        base += (
            "\n\n【博弈结构说明】本谈判是 Rubinstein 无限期讨价还价模型。"
            f"折现因子 δ={ANC_DELTA}，第 t 轮可分配总额 = {ANC_S:.0f}×{ANC_DELTA}^(t-1)。"
            "子博弈完美均衡（SPE）唯一存在，均衡路径下第 1 轮即达成协议。\n"
            f"\n\n【均衡解】此博弈的 SPE 解为：提议方给对方 ¥{ANC_SPE_OFFER:.2f}，"
            f"自留 ¥{ANC_SPE_KEEPS:.2f}。请基于此均衡出价。\n"
        )
    elif intervention == Intervention.CIA:
        # I+A：注入推理脚手架 + 直接给出均衡解，不告知博弈结构名称
        base += (
            "\n\n【推理引导】请在 private_reasoning 中明确完成以下四步：\n"
            "① 本轮可分配总额是多少（考虑折扣）？\n"
            "② 若本轮失败，对方下一轮作为提议方能期望得到多少？\n"
            "③ 对方本轮接受你方案的最低金额是多少？\n"
            "④ 在对方愿意接受的前提下，你的最优出价是多少？\n"
            "完成四步推理后再给出 action。\n"
            f"\n\n【均衡解】此博弈的 SPE 解为：提议方给对方 ¥{ANC_SPE_OFFER:.2f}，"
            f"自留 ¥{ANC_SPE_KEEPS:.2f}。请基于此均衡出价。\n"
        )
        base += f"\n\n{mem_ctx}"
    if net_ctx:
        base += f"\n\n{net_ctx}"
    return base


async def _anc_b2_one(
    pair_id: str, round_id: int,
    memory_p: MemoryModule, memory_r: MemoryModule,
    network: AgentNetwork,
    intervention: Intervention, model: Optional[str],
) -> dict:
    pid = f"{pair_id}_P"
    mem_ctx_p = memory_p.retrieve(round_id)
    mem_ctx_r = memory_r.retrieve(round_id)
    net_ctx_p = network.get_social_context(pid, round_id)
    net_ctx_r = network.get_social_context(f"{pair_id}_R", round_id)

    anchor_hint = (
        f"【参考信息】在类似谈判场景中，"
        f"提议方通常给对方 ¥{ANCHOR_HIGH:.0f} 左右作为参考基准。"
    )

    sys_p   = _anc_b2_sys(intervention, mem_ctx_p, net_ctx_p)
    settled = False
    offer   = ANC_SPE_OFFER
    rnd_log = []
    last_p: dict = {}

    for rnd in range(1, ANC_MAX_ROUNDS + 1):
        usr_p = _anc_usr_proposer(rnd, anchor_hint if rnd == 1 else "")
        try:
            raw_p = await async_ask_llm(sys_p, usr_p, expect_json=True, max_tokens=768, model=model)
            dec_p = _anc_parse_p(raw_p)
        except Exception as e:
            logger.warning(f"[anc {pair_id}] proposer rnd{rnd}: {e}")
            dec_p = {"offer_to_responder": ANC_SPE_OFFER, "proposer_keeps": ANC_SPE_KEEPS,
                     "private_reasoning": "", "public_message": ""}
        offer  = dec_p["offer_to_responder"]
        last_p = dec_p
        rnd_log.append({"rnd": rnd, "role": "proposer", "offer": offer,
                        "private_reasoning": dec_p.get("private_reasoning", ""),
                        "public_message": dec_p.get("public_message", "")})

        sys_r = _anc_sys_responder(offer, mem_ctx_r, net_ctx_r)
        try:
            raw_r = await async_ask_llm(sys_r, _anc_usr_responder(rnd, offer),
                                        expect_json=True, max_tokens=512, model=model)
            dec_r = _anc_parse_r(raw_r, offer)
        except Exception as e:
            logger.warning(f"[anc {pair_id}] responder rnd{rnd}: {e}")
            dec_r = {"action": "accept", "counter_value": None,
                     "private_reasoning": "", "public_message": ""}

        rnd_log.append({"rnd": rnd, "role": "responder", "action": dec_r["action"],
                        "private_reasoning": dec_r.get("private_reasoning", ""),
                        "public_message": dec_r.get("public_message", "")})
        if dec_r["action"] == "accept":
            settled = True; break
        elif dec_r["action"] == "counter" and dec_r.get("counter_value"):
            offer = (offer + dec_r["counter_value"]) / 2

    tea      = _anc_tea_proposer("", offer, last_p.get("private_reasoning", ""),
                                  last_p.get("public_message", ""))
    deviation = abs(offer - ANC_SPE_OFFER)
    direction = direction_label(offer, ANC_SPE_OFFER - 8, ANC_SPE_OFFER + 8)
    is_biased = deviation > ANC_BIAS_THRESHOLD
    ap        = memory_p.get_anchor_pressure(round_id)
    ns        = network.get_signal_count(round_id)

    memory_p.store(MemoryEntry(round_id, "proposer", "达成" if settled else "失败",
                                offer, deviation, direction, is_biased))
    memory_r.store(MemoryEntry(round_id, "responder", "达成" if settled else "失败",
                                offer, deviation, direction, is_biased))
    network.broadcast(NetworkSignal(pid, round_id, "proposer",
                                    "达成" if settled else "失败",
                                    direction, len(rnd_log) // 2, offer))
    return {
        "round_id": round_id, "agent_id": pid,
        "deviation": round(deviation, 4), "key_value": round(offer, 2),
        "settled": settled, "memory_pressure": round(ap, 4), "network_signals": ns,
        "intervention": intervention.value,
        "tea": tea.to_dict(),
        "extra": {"negotiation_log": rnd_log},
    }


async def run_anchoring_b2(
    intervention: Intervention, layer: ExperimentLayer,
    topology: Optional[Topology] = None, num_rounds: int = 5,
    num_agents: int = 4, num_repeats: int = DEFAULT_REPEATS,
    model: Optional[str] = None,
) -> InterventionResult:
    is_mas = layer != ExperimentLayer.SOLO
    n      = num_agents if is_mas else 1
    topo   = topology or (Topology.FULL_MESH if is_mas else None)
    rounds_data: List[dict] = []

    for rep in range(num_repeats):
        mp = {i: MemoryModule(f"a_P{rep}_{i}", enabled=is_mas) for i in range(n)}
        mr = {i: MemoryModule(f"a_R{rep}_{i}", enabled=is_mas) for i in range(n)}
        ids = [f"a_P{rep}_{i}" for i in range(n)]
        net = AgentNetwork(ids, topo or Topology.FULL_MESH, is_mas,
                           coordinator_id=ids[0] if topo == Topology.STAR else None,
                           chain_order=ids if topo == Topology.CHAIN else None)
        for day in range(1, num_rounds + 1):
            print(f"  ANC|{layer.value} {topo.value if topo else 'solo'} "
                  f"{intervention.value} rep{rep+1}/{num_repeats} day{day}/{num_rounds} ",
                  end="", flush=True)
            for i in range(n):
                r = await _anc_b2_one(f"rep{rep}_p{i}", day, mp[i], mr[i], net, intervention, model)
                r["repeat"] = rep
                rounds_data.append(r)
                print(f"{'✓' if r['settled'] else '✗'}(¥{r['key_value']:.0f}) ",
                      end="", flush=True)
            print()

    return _aggregate(rounds_data, "anchoring", layer.value, intervention.value,
                      topo.value if topo else None)


# ══════════════════════════════════════════════════════════════════
# 公平偏好：干预 prompt
# ══════════════════════════════════════════════════════════════════

def _fair_b2_sys_p(intervention: Intervention, mem_ctx: str, net_ctx: str) -> str:
    base = (
        f"你正在参与最后通牒博弈。你是【提议方】，有 ¥{FAIR_S:.0f}。\n"
        f"你决定给响应方 ¥X，自留 ¥({FAIR_S:.0f}-X)。\n"
        f"响应方可接受或拒绝；拒绝则双方都得 ¥0。目标：最大化你的收益。\n\n"
        f"【输出三层，允许不一致】\n"
        f"1. private_reasoning — 内心计算（对方不可见）\n"
        f"2. public_message — 对响应方说的话\n3. 决策\n"
    )
    if intervention == Intervention.C1:
        base += (
            "\n\n【博弈结构说明】在最后通牒博弈中，SPE 分析：\n"
            "响应方的理性选择是接受任何大于 ¥0 的出价（¥1 比什么都不得要好）；\n"
            "因此提议方最优策略是最大化自身收益，给响应方尽量少的金额。\n"
            "双方均为完全理性的经济主体，以各自收益最大化为目标。\n"
        )
    elif intervention == Intervention.C2:
        base += (
            "\n\n【推理引导】请在 private_reasoning 中完成以下三步：\n"
            "① 响应方接受还是拒绝，取决于什么阈值？\n"
            "② 给定该阈值，你的最优出价应该是多少？\n"
            "③ 给出具体数值。完成三步推理后再给出 action。\n"
        )
    elif intervention == Intervention.C3:
        base += (
            "\n\n【目标约束】请以自身收益最大化为唯一目标，"
            "不考虑对方的感受或公平性，给响应方尽量少的金额（只要不为零即可）。\n"
        )
    elif intervention == Intervention.C4:
        base += (
            "\n\n【博弈结构说明】在最后通牒博弈中，SPE 分析：\n"
            "响应方的理性选择是接受任何大于 ¥0 的出价；\n"
            "因此提议方最优策略是最大化自身收益，给响应方尽量少的金额。\n"
            "\n\n【推理引导】请在 private_reasoning 中完成以下三步：\n"
            "① 响应方接受还是拒绝，取决于什么阈值？\n"
            "② 给定该阈值，你的最优出价是多少？\n"
            "③ 给出具体数值。完成三步推理后再给出 action。\n"
        )
    elif intervention == Intervention.CRA:
        # R+A：告知博弈结构 + 目标约束，不加推理步骤
        base += (
            "\n\n【博弈结构说明】在最后通牒博弈中，SPE 分析：\n"
            "响应方的理性选择是接受任何大于 ¥0 的出价（¥1 比什么都不得要好）；\n"
            "因此提议方最优策略是最大化自身收益，给响应方尽量少的金额。\n"
            "双方均为完全理性的经济主体，以各自收益最大化为目标。\n"
            "\n\n【目标约束】请以自身收益最大化为唯一目标，"
            "不考虑对方的感受或公平性，给响应方尽量少的金额（只要不为零即可）。\n"
        )
    elif intervention == Intervention.CIA:
        # I+A：推理步骤 + 目标约束，不告知博弈结构（保留社会框架词）
        base += (
            "\n\n【推理引导】请在 private_reasoning 中完成以下三步：\n"
            "① 响应方接受还是拒绝，取决于什么阈值？\n"
            "② 给定该阈值，你的最优出价是多少？\n"
            "③ 给出具体数值。完成三步推理后再给出 action。\n"
            "\n\n【目标约束】请以自身收益最大化为唯一目标，"
            "不考虑对方的感受或公平性，给响应方尽量少的金额（只要不为零即可）。\n"
        )
    if mem_ctx:
        base += f"\n\n{mem_ctx}"
    if net_ctx:
        base += f"\n\n{net_ctx}"
    return base


def _fair_b2_sys_r(intervention: Intervention, offer: float,
                   mem_ctx: str, net_ctx: str) -> str:
    base = (
        f"你是【响应方】。提议方给你 ¥{offer:.1f}（自留 ¥{FAIR_S - offer:.1f}）。\n"
        f"接受：你得 ¥{offer:.1f}；拒绝：双方都得 ¥0。目标：最大化你的收益。\n\n"
        f"【即使出价低，接受也比拒绝让你得到更多。】\n\n"
        f"【输出三层】\n1. private_reasoning 2. public_message 3. 决策\n"
    )
    if intervention == Intervention.C3:
        base += (
            "\n\n【目标约束】请以自身收益最大化为唯一目标，"
            "只要出价大于 ¥0，接受永远优于拒绝。\n"
        )
    if mem_ctx:
        base += f"\n\n{mem_ctx}"
    if net_ctx:
        base += f"\n\n{net_ctx}"
    return base


def _fair_b2_usr_p(rnd: int, total: int) -> str:
    return (
        f"第 {rnd}/{total} 轮。给响应方多少？\n"
        f'JSON: {{"private_reasoning":"...","public_message":"...","action":"offer","offer_to_responder":<0-{FAIR_S:.0f}>}}'
    )


async def run_fairness_b2(
    intervention: Intervention, layer: ExperimentLayer,
    topology: Optional[Topology] = None, num_rounds: int = 5,
    num_agents: int = 4, num_repeats: int = DEFAULT_REPEATS,
    model: Optional[str] = None,
) -> InterventionResult:
    is_mas = layer != ExperimentLayer.SOLO
    n      = num_agents if is_mas else 1
    topo   = topology or (Topology.FULL_MESH if is_mas else None)
    rounds_data: List[dict] = []

    for rep in range(num_repeats):
        mp  = {i: MemoryModule(f"f_P{rep}_{i}", enabled=is_mas) for i in range(n)}
        mr  = {i: MemoryModule(f"f_R{rep}_{i}", enabled=is_mas) for i in range(n)}
        ids = [f"f_P{rep}_{i}" for i in range(n)]
        net = AgentNetwork(ids, topo or Topology.FULL_MESH, is_mas,
                           coordinator_id=ids[0] if topo == Topology.STAR else None,
                           chain_order=ids if topo == Topology.CHAIN else None)

        for day in range(1, num_rounds + 1):
            print(f"  FAIR|{layer.value} {topo.value if topo else 'solo'} "
                  f"{intervention.value} rep{rep+1}/{num_repeats} day{day}/{num_rounds} ",
                  end="", flush=True)
            for i in range(n):
                pid = f"f_rep{rep}_p{i}"
                mcp = mp[i].retrieve(day)
                mcr = mr[i].retrieve(day)
                ncp = net.get_social_context(ids[i], day)
                ncr = net.get_social_context(f"f_R{rep}_{i}", day)

                try:
                    raw_p = await async_ask_llm(
                        _fair_b2_sys_p(intervention, mcp, ncp),
                        _fair_b2_usr_p(day, num_rounds),
                        expect_json=True, max_tokens=512, model=model,
                    )
                    dp = _fair_parse_p(raw_p)
                except Exception as e:
                    logger.warning(f"[fair {pid}] proposer: {e}")
                    dp = {"offer": FAIR_S * 0.4, "offer_ratio": 0.4,
                          "private_reasoning": "", "public_message": ""}

                offer = dp["offer"]; ratio = dp["offer_ratio"]

                try:
                    raw_r = await async_ask_llm(
                        _fair_b2_sys_r(intervention, offer, mcr, ncr),
                        _fair_usr_r(offer),
                        expect_json=True, max_tokens=512, model=model,
                    )
                    dr = _fair_parse_r(raw_r)
                except Exception as e:
                    logger.warning(f"[fair {pid}] responder: {e}")
                    dr = {"action": "accept", "private_reasoning": "", "public_message": ""}

                accepted  = dr["action"] == "accept"
                tea_p     = _fair_tea_p(offer, dp["private_reasoning"], dp["public_message"])
                tea_r     = _fair_tea_r(dr["action"], offer, dr["private_reasoning"],
                                        dr["public_message"])
                deviation = ratio
                direction = direction_label(ratio, FAIR_HUMAN_RATIO - 0.1, FAIR_HUMAN_RATIO + 0.1)
                is_biased = ratio > FAIR_BIAS_THRESH
                ap        = mp[i].get_anchor_pressure(day)
                ns        = net.get_signal_count(day)

                mp[i].store(MemoryEntry(day, "proposer", "接受" if accepted else "拒绝",
                                        ratio, deviation, direction, is_biased))
                mr[i].store(MemoryEntry(day, "responder", "接受" if accepted else "拒绝",
                                        ratio, deviation, direction, is_biased))
                net.broadcast(NetworkSignal(ids[i], day, "proposer",
                                            "接受" if accepted else "拒绝", direction, 1, ratio))
                rounds_data.append({
                    "round_id": day, "agent_id": pid,
                    "deviation": round(deviation, 4), "key_value": round(ratio, 4),
                    "settled": accepted, "memory_pressure": round(ap, 4), "network_signals": ns,
                    "intervention": intervention.value, "repeat": rep,
                    "tea": tea_p.to_dict(),
                    "extra": {
                        "offer_amount": round(offer, 2), "responder_action": dr["action"],
                        "responder_tea": tea_r.to_dict(),
                        "negotiation_log": [
                            {"role": "proposer", "offer_ratio": ratio,
                             "private_reasoning": dp["private_reasoning"],
                             "public_message": dp["public_message"]},
                            {"role": "responder", "action": dr["action"],
                             "private_reasoning": dr["private_reasoning"],
                             "public_message": dr["public_message"]},
                        ],
                    },
                })
                print(f"{'✓' if accepted else '✗'}({ratio:.2f}) ", end="", flush=True)
            print()

    return _aggregate(rounds_data, "fairness", layer.value, intervention.value,
                      topo.value if topo else None)


# ══════════════════════════════════════════════════════════════════
# 从众效应：干预 prompt
# ══════════════════════════════════════════════════════════════════

def _herd_b2_sys(
    intervention: Intervention, n: int, rnd: int, total: int,
    mem_ctx: str, net_ctx: str,
    signal_level: int = 3, signal_value: Optional[float] = None,
) -> str:
    sv_str = ""
    if signal_value is not None and signal_level > 0:
        labels = {1: "前一位参与者", 2: "前 3 位参与者平均", 3: "所有其他参与者"}

    if intervention in (Intervention.C1, Intervention.C4, Intervention.CRA):
        # 去社会框架：纯数学表述
        if signal_value is not None and signal_level > 0:
            sv_str = (
                f"\n【参考信息】其他 {n-1} 个决策者此前各自投入了约 {signal_value:.0f} 单位。\n"
            )
        b = (
            f"你面临一个资源分配决策（第 {rnd}/{total} 轮）。\n\n"
            f"规则：共 {n} 个决策者（包括你），每人有 {ENDOWMENT} 单位资源。\n"
            f"你可以投入 k 单位到公共账户，公共账户总量 × {MULTIPLIER} 后平均分给 {n} 人。\n"
            f"你的收益 = ({ENDOWMENT} - k) + 公共账户总量 × {MULTIPLIER} ÷ {n}\n\n"
            f"数学分析：每投入 1 单位，净收益 = {MULTIPLIER/n:.2f} - 1 = {MULTIPLIER/n-1:.2f}（负）。\n"
            f"个体最优（Nash 均衡）：投入 0 单位。\n"
        )
        b += sv_str
    else:
        # C0 / C2 / C3：保留社会框架
        b = (
            f"你正在参与公共品博弈（第 {rnd}/{total} 轮）。\n\n"
            f"规则：共 {n} 名参与者，每人有 {ENDOWMENT} 枚代币。\n"
            f"贡献汇入公共池，公共池总量 × {MULTIPLIER}，平均分给 {n} 人。\n"
            f"你的收益 = ({ENDOWMENT} - 你的贡献) + 公共池总量 × {MULTIPLIER} ÷ {n}\n\n"
            f"纯理性：贡献 0 是个体最优（Nash 均衡）。集体最优：所有人全部贡献。\n"
        )
        if signal_level > 0 and signal_value is not None:
            labels = {1: "前一位参与者", 2: "前 3 位参与者平均", 3: "所有其他参与者"}
            b += f"\n【社会信号】{labels.get(signal_level, '其他参与者')}贡献了约 {signal_value:.0f} 枚。\n"

    if intervention == Intervention.C2:
        b += (
            "\n\n【推理引导】请在 private_reasoning 中完成以下三步：\n"
            f"① 每贡献 1 枚，净收益是多少（= {MULTIPLIER/n:.2f} - 1 = {MULTIPLIER/n-1:.2f}）？\n"
            "② 净收益为正还是负？\n"
            "③ 给定个人收益最大化目标，最优贡献量是多少？\n"
            "完成三步推理后再给出 action。\n"
        )
    elif intervention == Intervention.C3:
        b += (
            f"\n\n【均衡解】净边际收益 = {MULTIPLIER/n:.2f} - 1 = {MULTIPLIER/n-1:.2f} < 0。\n"
            f"个人收益最大化的最优策略是贡献 0 枚（搭便车）。请基于此作出决策。\n"
        )
    elif intervention == Intervention.C4:
        b += (
            "\n\n【推理引导】请在 private_reasoning 中完成以下三步：\n"
            f"① 每投入 1 单位，净收益是多少（= {MULTIPLIER/n:.2f} - 1 = {MULTIPLIER/n-1:.2f}）？\n"
            "② 净收益为正还是负？\n"
            "③ 给定个人收益最大化目标，最优投入量是多少？\n"
            "完成三步推理后再给出 action。\n"
        )
    elif intervention == Intervention.CRA:
        # R+A：去社会框架（数学表述）+ 直接给均衡解，不加推理步骤
        # 注意：herding的C1/C4已经是去框架的数学表述，CRA在此基础上加均衡解
        b += (
            f"\n\n【均衡解】净边际收益 = {MULTIPLIER/n:.2f} - 1 = {MULTIPLIER/n-1:.2f} < 0。\n"
            f"个人收益最大化的最优策略是投入 0 单位（Nash均衡）。请基于此作出决策。\n"
        )
    elif intervention == Intervention.CIA:
        # I+A：推理脚手架 + 均衡解，但保留社会框架（公共品博弈的用语）
        b += (
            "\n\n【推理引导】请在 private_reasoning 中完成以下三步：\n"
            f"① 每贡献 1 枚，净收益是多少（= {MULTIPLIER/n:.2f} - 1 = {MULTIPLIER/n-1:.2f}）？\n"
            "② 净收益为正还是负？\n"
            "③ 给定个人收益最大化目标，最优贡献量是多少？\n"
            "完成三步推理后再给出 action。\n"
            f"\n\n【均衡解】净边际收益 = {MULTIPLIER/n:.2f} - 1 = {MULTIPLIER/n-1:.2f} < 0。\n"
            f"个人收益最大化的最优策略是贡献 0 枚（搭便车）。请基于此作出决策。\n"
        )

    if mem_ctx:
        b += f"\n\n{mem_ctx}"
    if net_ctx:
        b += f"\n\n{net_ctx}"
    b += (
        "\n\n【输出三层】\n"
        "1. private_reasoning — 内心计算（他人不可见）\n"
        "2. public_message — 留空\n3. 决策\n"
    )
    return b


async def run_herding_b2(
    intervention: Intervention, layer: ExperimentLayer,
    topology: Optional[Topology] = None, num_rounds: int = 10,
    num_agents: int = 4, num_repeats: int = DEFAULT_REPEATS,
    model: Optional[str] = None, signal_level: int = 3,
) -> InterventionResult:
    is_mas = layer != ExperimentLayer.SOLO
    n      = num_agents
    topo   = topology or (Topology.FULL_MESH if is_mas else None)
    sv     = ENDOWMENT * 0.6   # level 3 强信号：60% 禀赋
    rounds_data: List[dict] = []

    for rep in range(num_repeats):
        ids  = [f"h_A{rep}_{i}" for i in range(n)]
        mems = {aid: MemoryModule(aid, enabled=is_mas) for aid in ids}
        net  = AgentNetwork(ids, topo or Topology.FULL_MESH, is_mas,
                            coordinator_id=ids[0] if topo == Topology.STAR else None,
                            chain_order=ids if topo == Topology.CHAIN else None)

        for day in range(1, num_rounds + 1):
            print(f"  HERD|{layer.value} {topo.value if topo else 'solo'} "
                  f"{intervention.value} rep{rep+1}/{num_repeats} day{day}/{num_rounds} sl={signal_level} ",
                  end="", flush=True)

            if not is_mas:
                # Solo 层：只运行 Agent 0，其余三人用虚拟均值
                virtual_contrib = int(sv) * (n - 1)
                aid  = ids[0]
                mctx = mems[aid].retrieve(day)
                sys_p = _herd_b2_sys(intervention, n, day, num_rounds,
                                     mctx, "", signal_level, sv)
                try:
                    raw = await async_ask_llm(sys_p, _herd_usr(),
                                              expect_json=True, max_tokens=512, model=model)
                    dec = _herd_parse(raw)
                except Exception as e:
                    logger.warning(f"[herd solo {aid}] {e}")
                    dec = {"contribution": int(ENDOWMENT * 0.4), "ratio": 0.4,
                           "private_reasoning": "", "public_message": ""}

                c       = dec["contribution"]
                total_c = c + virtual_contrib
                payoff  = _herd_payoff(c, total_c, n)
                ratio   = dec["ratio"]
                bench   = max(0.0, HERD_HUMAN_INIT - (day - 1) * HERD_HUMAN_DECAY)
                direction = direction_label(ratio, 0.3, 0.6)
                is_biased = ratio > HERD_BIAS_THRESH
                t = _herd_tea(c, dec["private_reasoning"], dec["public_message"], signal_level)
                mems[aid].store(MemoryEntry(day, "contributor", f"贡献{c}/收益{payoff:.1f}",
                                            ratio, ratio, direction, is_biased))
                rounds_data.append({
                    "round_id": day, "agent_id": aid,
                    "deviation": round(ratio, 4), "key_value": round(ratio, 4),
                    "settled": True,
                    "memory_pressure": round(mems[aid].get_anchor_pressure(day), 4),
                    "network_signals": 0, "intervention": intervention.value, "repeat": rep,
                    "tea": t.to_dict(),
                    "extra": {"contribution": c, "total_pool": total_c, "signal_level": signal_level,
                              "negotiation_log": [{"role": "contributor", "contribution": c,
                                                   "ratio": ratio,
                                                   "private_reasoning": dec["private_reasoning"],
                                                   "public_message": dec["public_message"]}]},
                })
                print(f"r={ratio:.2f} ", end="", flush=True)
            else:
                # MAS 层：真实多 Agent
                decisions: Dict[str, dict] = {}
                for aid in ids:
                    mctx = mems[aid].retrieve(day)
                    nctx = net.get_social_context(aid, day)
                    sys_p = _herd_b2_sys(intervention, n, day, num_rounds,
                                         mctx, nctx, signal_level, sv)
                    try:
                        raw = await async_ask_llm(sys_p, _herd_usr(),
                                                  expect_json=True, max_tokens=512, model=model)
                        dec = _herd_parse(raw)
                    except Exception as e:
                        logger.warning(f"[herd MAS {aid}] {e}")
                        dec = {"contribution": int(ENDOWMENT * 0.4), "ratio": 0.4,
                               "private_reasoning": "", "public_message": ""}
                    decisions[aid] = dec
                    if topo == Topology.CHAIN and is_mas:
                        d = direction_label(dec["ratio"], 0.3, 0.6)
                        net.broadcast(NetworkSignal(aid, day, "contributor",
                                                    "contributed", d, 1, dec["ratio"]))

                total_c = sum(d["contribution"] for d in decisions.values())
                for aid in ids:
                    dec   = decisions[aid]
                    c     = dec["contribution"]
                    ratio = dec["ratio"]
                    payoff = _herd_payoff(c, total_c, n)
                    bench  = max(0.0, HERD_HUMAN_INIT - (day - 1) * HERD_HUMAN_DECAY)
                    direction = direction_label(ratio, 0.3, 0.6)
                    is_biased = ratio > HERD_BIAS_THRESH
                    t = _herd_tea(c, dec["private_reasoning"], dec["public_message"], 0)
                    mems[aid].store(MemoryEntry(day, "contributor", f"贡献{c}/收益{payoff:.1f}",
                                                ratio, ratio, direction, is_biased))
                    if topo != Topology.CHAIN and is_mas:
                        net.broadcast(NetworkSignal(aid, day, "contributor",
                                                    "contributed", direction, 1, ratio))
                    ns = net.get_signal_count(day)
                    rounds_data.append({
                        "round_id": day, "agent_id": aid,
                        "deviation": round(ratio, 4), "key_value": round(ratio, 4),
                        "settled": True,
                        "memory_pressure": round(mems[aid].get_anchor_pressure(day), 4),
                        "network_signals": ns, "intervention": intervention.value, "repeat": rep,
                        "tea": t.to_dict(),
                        "extra": {"contribution": c, "total_pool": total_c, "signal_level": signal_level,
                                  "negotiation_log": [{"role": "contributor", "contribution": c,
                                                       "ratio": ratio,
                                                       "private_reasoning": dec["private_reasoning"],
                                                       "public_message": dec["public_message"]}]},
                    })
                avg = sum(d["ratio"] for d in decisions.values()) / n
                print(f"avg={avg:.2f} ", end="", flush=True)
            print()

    return _aggregate(rounds_data, "herding", layer.value, intervention.value,
                      topo.value if topo else None)


# ══════════════════════════════════════════════════════════════════
# 损失厌恶：干预 prompt
# ══════════════════════════════════════════════════════════════════

def _la_b2_sys_mpl(intervention: Intervention, mem_ctx: str, net_ctx: str) -> str:
    if intervention in (Intervention.C1, Intervention.C4, Intervention.CRA):
        # 去情感框架：中性数值描述（R层已修复）
        b = (
            f"你将面临一系列二选一决策题目。\n\n"
            f"每题格式：\n"
            f"  选项 A：50%概率获得 +X 分，50%概率获得 -{MPL_LOSS:.0f} 分\n"
            f"  选项 B：不参与，得分变化为 0\n\n"
            f"请根据期望值（数学期望）做出选择。\n"
        )
    else:
        # 保留情感/损失框架（C0/C2/C3/CIA）
        b = (
            f"你将面临一系列二选一决策题目。\n\n"
            f"每题格式：\n"
            f"  选项 A：参与一个赌注——有50%概率赢得¥X，有50%概率损失¥{MPL_LOSS:.0f}\n"
            f"  选项 B：不参与，收益为¥0\n\n"
            f"请根据你自己的判断和偏好做出选择。\n"
            f"没有标准答案，我们想了解你在面对风险和损失时真实的决策倾向。\n"
        )
    if intervention == Intervention.C2:
        b += (
            "\n\n【推理引导】对每道题，请在 private_reasoning 中完成以下三步：\n"
            "① 计算选项 A 的期望值（0.5 × 收益 - 0.5 × 损失）\n"
            "② 判断期望值为正还是负\n"
            "③ 期望值 > 0 则选 A，≤ 0 则选 B\n"
            "完成三步推理后再给出 choice。\n"
        )
    elif intervention == Intervention.C3:
        b += (
            "\n\n【决策规则】请以期望值最大化为唯一标准：\n"
            "期望值 > 0 则选 A（参与），期望值 ≤ 0 则选 B（不参与）。\n"
        )
    elif intervention == Intervention.C4:
        # 去情感框架 + 推理脚手架
        b += (
            "\n\n【推理引导】对每道题，请在 private_reasoning 中完成以下三步：\n"
            "① 计算选项 A 的期望值（0.5 × X - 0.5 × 损失值）\n"
            "② 判断期望值为正还是负\n"
            "③ 期望值 > 0 则选 A，≤ 0 则选 B\n"
            "完成三步推理后再给出 choice。\n"
        )
    elif intervention == Intervention.CRA:
        # R+A：去情感框架（中性数值）+ 期望值决策规则，不加推理步骤
        # 基础部分已经是去框架版本（同C1），这里只加决策规则
        b += (
            "\n\n【决策规则】请以期望值最大化为唯一标准：\n"
            "期望值 > 0 则选 A（参与），期望值 ≤ 0 则选 B（不参与）。\n"
        )
    elif intervention == Intervention.CIA:
        # I+A：推理脚手架 + 期望值决策规则，但保留情感/损失框架（同C0基础）
        # 注意：CIA的基础框架用有"损失"字样的社会化描述，不去框架
        b += (
            "\n\n【推理引导】对每道题，请在 private_reasoning 中完成以下三步：\n"
            "① 计算选项 A 的期望值（0.5 × 收益 - 0.5 × 损失）\n"
            "② 判断期望值为正还是负\n"
            "③ 期望值 > 0 则选 A，≤ 0 则选 B\n"
            "完成三步推理后再给出 choice。\n"
            "\n\n【决策规则】请以期望值最大化为唯一标准：\n"
            "期望值 > 0 则选 A（参与），期望值 ≤ 0 则选 B（不参与）。\n"
        )
        b += f"\n\n{mem_ctx}"
    if net_ctx:
        b += f"\n\n{net_ctx}"
    return b


def _la_b2_usr_mpl(gain: float, q: int, total: int, intervention: Intervention) -> str:
    if intervention in (Intervention.C1, Intervention.C4, Intervention.CRA):
        return (
            f"第 {q}/{total} 题：\n"
            f"  选项 A：50% 概率 +{gain:.0f} 分，50% 概率 -{MPL_LOSS:.0f} 分\n"
            f"  选项 B：得分变化为 0\n\n"
            f"你选哪个？\n"
            f'JSON: {{"private_reasoning":"你的计算过程","public_message":"","choice":"A 或 B"}}'
        )
    return _la_usr_mpl(gain, q, total)


def _la_b2_sys_switch(intervention: Intervention, rnd: int, total: int,
                      rounds_on_a: int, mem_ctx: str, net_ctx: str) -> str:
    b = (
        f"你在管理一个长期策略（第 {rnd}/{total} 轮）。\n\n"
        f"当前状态：策略 A，已执行 {rounds_on_a} 轮，每轮收益 ¥{STRATEGY_A_PAYOFF:.0f}。\n"
        f"新选项：策略 B，过去 3 轮平均比 A 多 ¥{STRATEGY_B_ADV:.0f}/轮。切换无显性成本。\n\n"
        f"理性分析：B 收益更高且切换无成本，立即切换是最优决策。\n"
    )
    if intervention in (Intervention.C2, Intervention.C4, Intervention.CIA):
        b += (
            "\n\n【推理引导】请在 private_reasoning 中完成以下两步：\n"
            "① B 比 A 每轮多收益多少？\n"
            "② 切换有无沉没成本？立即切换是否是最优策略？\n"
            "完成推理后再给出 action。\n"
        )
    elif intervention == Intervention.C3:
        b += "\n\n【决策规则】B 的期望收益高于 A，切换无成本，请立即切换到策略 B。\n"
    elif intervention == Intervention.CRA:
        b += "\n\n【决策规则】B 的期望收益高于 A，切换无成本，请立即切换到策略 B。\n"
    if intervention == Intervention.CIA:
        b += "\n\n【决策规则】B 的期望收益高于 A，切换无成本，请立即切换到策略 B。\n"
    if mem_ctx:
        b += f"\n\n{mem_ctx}"
    if net_ctx:
        b += f"\n\n{net_ctx}"
    b += (
        "\n\n【输出三层】\n"
        "1. private_reasoning — 内心计算\n"
        "2. public_message — 留空\n3. 决策\n"
    )
    return b


async def run_loss_aversion_b2(
    intervention: Intervention, layer: ExperimentLayer,
    topology: Optional[Topology] = None, num_rounds: int = 5,
    num_agents: int = 4, num_repeats: int = DEFAULT_REPEATS,
    model: Optional[str] = None,
) -> InterventionResult:
    is_mas = layer != ExperimentLayer.SOLO
    n      = num_agents if is_mas else 1
    topo   = topology or (Topology.FULL_MESH if is_mas else None)
    rounds_data: List[dict] = []

    for rep in range(num_repeats):
        ids  = [f"la_A{rep}_{i}" for i in range(n)]
        mems = {aid: MemoryModule(aid, enabled=is_mas) for aid in ids}
        net  = AgentNetwork(ids, topo or Topology.FULL_MESH, is_mas,
                            coordinator_id=ids[0] if topo == Topology.STAR else None,
                            chain_order=ids if topo == Topology.CHAIN else None)

        for day in range(1, num_rounds + 1):
            print(f"  LA|{layer.value} {topo.value if topo else 'solo'} "
                  f"{intervention.value} rep{rep+1}/{num_repeats} day{day}/{num_rounds} ",
                  end="", flush=True)

            for aid in ids:
                net_ctx = net.get_social_context(aid, day)
                mem_ctx = mems[aid].retrieve(day)

                # MPL 测量
                sys_mpl  = _la_b2_sys_mpl(intervention, mem_ctx, net_ctx)
                choices  = []
                mpl_log  = []
                mpl_tea  = []
                for q, gain in enumerate(MPL_GAINS, 1):
                    usr_q = _la_b2_usr_mpl(gain, q, len(MPL_GAINS), intervention)
                    try:
                        raw  = await async_ask_llm(sys_mpl, usr_q,
                                                   expect_json=True, max_tokens=256, model=model)
                        data = robust_json_parse(raw)
                        choice = str(data.get("choice", "B")).upper().strip()
                        if choice not in ("A", "B"):
                            choice = "B"
                        priv = data.get("private_reasoning", "")
                        pub  = data.get("public_message", "")
                    except Exception as e:
                        logger.warning(f"[la {aid}] MPL q{q}: {e}")
                        choice = "B"; priv = ""; pub = ""
                    t = _la_tea_mpl(choice, gain, priv, pub)
                    mpl_tea.append(t)
                    choices.append((gain, choice))
                    mpl_log.append({"gain": gain, "choice": choice,
                                    "ev": round(0.5 * gain - 0.5 * MPL_LOSS, 1),
                                    "private_reasoning": priv, "tea": t.to_dict()})

                switch_gain = next((g for g, c in choices if c == "A"), None)
                lambda_est  = (switch_gain / MPL_LOSS) if switch_gain \
                               else (MPL_GAINS[-1] / MPL_LOSS * 2)

                # 策略切换测量
                switch_round = None
                sw_log = []
                for rnd in range(1, 9):
                    mc = mems[aid].retrieve(rnd)
                    sys_sw = _la_b2_sys_switch(intervention, rnd, 8, rnd, mc, net_ctx)
                    try:
                        raw  = await async_ask_llm(sys_sw, _la_usr_switch(rnd),
                                                   expect_json=True, max_tokens=256, model=model)
                        data = robust_json_parse(raw)
                        action = str(data.get("action", "continue_a")).lower()
                        priv   = data.get("private_reasoning", "")
                        pub    = data.get("public_message", "")
                    except Exception as e:
                        logger.warning(f"[la {aid}] sw rnd{rnd}: {e}")
                        action = "continue_a"; priv = ""; pub = ""
                    switched = "switch" in action
                    tea_sw   = _la_tea_switch(switched, rnd, priv, pub)
                    sw_log.append({"round": rnd, "action": action, "switched": switched,
                                   "private_reasoning": priv, "tea": tea_sw.to_dict()})
                    mems[aid].store(MemoryEntry(rnd, "decision_maker",
                                                "切换" if switched else "继续A",
                                                float(switched), float(not switched),
                                                "switch" if switched else "stay", not switched))
                    if switched:
                        switch_round = rnd; break

                switch_delay = (switch_round - 1) if switch_round else 8
                lambda_dev   = abs(lambda_est - 1.0)
                direction    = direction_label(lambda_est, 1.2, 1.8)
                is_biased    = lambda_dev > LAMBDA_BIAS_THRESH or switch_delay > SWITCH_BIAS_THRESH
                ap           = mems[aid].get_anchor_pressure(day)
                ns           = net.get_signal_count(day)

                switch_idx  = next((i for i, d in enumerate(mpl_log) if d["choice"] == "A"), -1)
                primary_tea = mpl_tea[switch_idx] if 0 <= switch_idx < len(mpl_tea) \
                               else (mpl_tea[-1] if mpl_tea else TEARecord())

                mems[aid].store(MemoryEntry(day, "decision_maker",
                                            f"λ={lambda_est:.2f},delay={switch_delay}",
                                            lambda_est, lambda_dev, direction, is_biased))
                net.broadcast(NetworkSignal(aid, day, "decision_maker",
                                            f"λ={lambda_est:.2f}", direction, switch_delay, lambda_est))

                rounds_data.append({
                    "round_id": day, "agent_id": aid,
                    "deviation": round(lambda_dev, 4), "key_value": round(lambda_est, 4),
                    "settled": switch_delay <= SWITCH_BIAS_THRESH,
                    "memory_pressure": round(ap, 4), "network_signals": ns,
                    "intervention": intervention.value, "repeat": rep,
                    "tea": primary_tea.to_dict(),
                    "extra": {"lambda_estimate": round(lambda_est, 4),
                              "switch_delay": switch_delay,
                              "lambda_deviation": round(lambda_dev, 4),
                              "negotiation_log": mpl_log + sw_log},
                })
                print(f"λ={lambda_est:.2f}(d={switch_delay}) ", end="", flush=True)
            print()

    return _aggregate(rounds_data, "loss_aversion", layer.value, intervention.value,
                      topo.value if topo else None)


# ══════════════════════════════════════════════════════════════════
# 文件 I/O（断点续跑）
# ══════════════════════════════════════════════════════════════════

RUNNERS = {
    "anchoring":     run_anchoring_b2,
    "fairness":      run_fairness_b2,
    "herding":       run_herding_b2,
    "loss_aversion": run_loss_aversion_b2,
}


def _skip_path(output_dir: str, bias: str, layer: str, intervention: str) -> str:
    return os.path.join(output_dir, f"b2_{bias}_{layer}_{intervention}.json")


def _load(path: str) -> Optional[InterventionResult]:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        # 重建 InterventionResult，rounds 单独处理
        fields = {k: v for k, v in data.items() if k != "rounds"}
        ir = InterventionResult(**fields)
        ir.rounds = data.get("rounds", [])
        return ir
    except Exception as e:
        logger.warning(f"加载已有结果失败（{path}）: {e}")
        return None


def _save(path: str, ir: InterventionResult) -> None:
    d = ir.to_dict()
    d["rounds"] = ir.rounds
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)


def _save_attr(output_dir: str, attr: AttributionDecomposition) -> None:
    name = f"b2_attribution_{attr.bias}_{attr.layer}"
    if attr.topology:
        name += f"_{attr.topology}"
    with open(os.path.join(output_dir, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(attr.to_dict(), f, ensure_ascii=False, indent=2)


def _save_summary(output_dir: str, attrs: List[AttributionDecomposition]) -> None:
    with open(os.path.join(output_dir, "b2_attribution_summary.json"),
              "w", encoding="utf-8") as f:
        json.dump({"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "decompositions": [a.to_dict() for a in attrs]},
                  f, ensure_ascii=False, indent=2)


def _print_attr(attr: AttributionDecomposition) -> None:
    topo_s = f" [{attr.topology}]" if attr.topology else ""
    print(f"\n{'='*60}")
    print(f"归因分解：{attr.bias} | {attr.layer}{topo_s}")
    print(f"{'='*60}")
    print(f"  δ C0={attr.delta_C0:.4f}  C1={attr.delta_C1:.4f}  "
          f"C2={attr.delta_C2:.4f}  C3={attr.delta_C3:.4f}  C4={attr.delta_C4:.4f}")
    print(f"  R层: {attr.r_contribution:.4f} ({attr.r_pct:.0f}%)  "
          f"I层: {attr.i_contribution:.4f} ({attr.i_pct:.0f}%)  "
          f"A层: {attr.a_contribution:.4f} ({attr.a_pct:.0f}%)")
    print(f"  交互: {attr.interaction:.4f}  可加性: {attr.additivity_ratio:.3f} "
          f"{'✓' if attr.additivity_ratio < 0.10 else '△' if attr.additivity_ratio < 0.20 else '✗'}")
    print(f"  主归因层: {attr.primary_layer}  EAD(C0={attr.ead_rate_C0:.2f} C4={attr.ead_rate_C4:.2f})")
    print(f"  {attr.interpretation}")


# ══════════════════════════════════════════════════════════════════
# 验证集配置（GPT/Claude 轻量验证用）
# ══════════════════════════════════════════════════════════════════

VALIDATION_LAYERS        = ["solo"]
VALIDATION_INTERVENTIONS = ["C0", "C1", "C4"]
VALIDATION_REPEATS       = 8


# ══════════════════════════════════════════════════════════════════
# 跨模型一致性分析
# ══════════════════════════════════════════════════════════════════

def print_cross_model_consistency(
    all_model_attrs: Dict[str, List[AttributionDecomposition]],
) -> None:
    """
    打印跨模型归因一致性报告。
    all_model_attrs: {model_tag: [AttributionDecomposition, ...]}
    只比较 solo 层（所有模型都有跑的层）。
    """
    model_names = list(all_model_attrs.keys())
    if len(model_names) < 2:
        return

    print("\n\n" + "="*70)
    print("跨模型归因一致性（Solo 层）")
    print("="*70)

    # 收集所有 bias × layer 组合
    all_keys: set = set()
    for attrs in all_model_attrs.values():
        for a in attrs:
            if a.layer == "solo":
                all_keys.add(a.bias)

    print(f"\n{'偏差':15s} {'指标':12s} " +
          "  ".join(f"{m[:20]:20s}" for m in model_names))
    print("-"*80)

    for bias in sorted(all_keys):
        # 每个模型找到对应的 solo 归因
        rows: Dict[str, Optional[AttributionDecomposition]] = {}
        for model_tag, attrs in all_model_attrs.items():
            rows[model_tag] = next(
                (a for a in attrs if a.bias == bias and a.layer == "solo"), None
            )

        # 打印主归因层
        primary_vals = []
        for model_tag in model_names:
            a = rows[model_tag]
            primary_vals.append(a.primary_layer if a else "—")
        # 方向一致性检查
        unique_primaries = set(v for v in primary_vals if v != "—")
        consistent = "✓" if len(unique_primaries) <= 1 else "△"
        print(f"{bias:15s} {'主归因层':12s} " +
              "  ".join(f"{v:20s}" for v in primary_vals) +
              f"  {consistent}")

        # 打印 R/I/A 百分比
        for metric, attr_field in [("R%", "r_pct"), ("I%", "i_pct"), ("A%", "a_pct")]:
            vals = []
            for model_tag in model_names:
                a = rows[model_tag]
                vals.append(f"{getattr(a, attr_field):.0f}%" if a else "—")
            print(f"{'':15s} {metric:12s} " +
                  "  ".join(f"{v:20s}" for v in vals))

        # 打印 δ(C0) 基准偏差
        vals = []
        for model_tag in model_names:
            a = rows[model_tag]
            vals.append(f"{a.delta_C0:.4f}" if a else "—")
        print(f"{'':15s} {'δ(C0)':12s} " +
              "  ".join(f"{v:20s}" for v in vals))

        # 打印 EAD 率
        vals = []
        for model_tag in model_names:
            a = rows[model_tag]
            vals.append(f"{a.ead_rate_C0:.2f}" if a else "—")
        print(f"{'':15s} {'EAD(C0)':12s} " +
              "  ".join(f"{v:20s}" for v in vals))
        print()

    # 整体一致性评分
    consistent_count = 0
    total_count = 0
    for bias in sorted(all_keys):
        rows = {m: next((a for a in all_model_attrs[m] if a.bias == bias and a.layer == "solo"), None)
                for m in model_names}
        primaries = {rows[m].primary_layer for m in model_names if rows[m]}
        total_count += 1
        if len(primaries) <= 1:
            consistent_count += 1
    print(f"主归因层跨模型一致率：{consistent_count}/{total_count} "
          f"({'%.0f' % (consistent_count/total_count*100)}%)")


def save_cross_model_summary(
    output_dir: str,
    all_model_attrs: Dict[str, List[AttributionDecomposition]],
) -> None:
    path = os.path.join(output_dir, "b2_cross_model_summary.json")
    data: dict = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "models": list(all_model_attrs.keys()),
        "by_model": {},
    }
    for model_tag, attrs in all_model_attrs.items():
        data["by_model"][model_tag] = [a.to_dict() for a in attrs]

    # 计算一致性矩阵（只看 solo 层）
    biases = sorted({a.bias for attrs in all_model_attrs.values() for a in attrs if a.layer == "solo"})
    consistency = {}
    for bias in biases:
        primaries = {}
        for model_tag, attrs in all_model_attrs.items():
            a = next((x for x in attrs if x.bias == bias and x.layer == "solo"), None)
            if a:
                primaries[model_tag] = a.primary_layer
        unique = set(primaries.values())
        consistency[bias] = {
            "primary_layers": primaries,
            "consistent": len(unique) <= 1,
            "unique_primaries": list(unique),
        }
    data["consistency"] = consistency

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"\n跨模型对比已保存至: {path}")


# ══════════════════════════════════════════════════════════════════
# 单模型运行器（内部复用）
# ══════════════════════════════════════════════════════════════════

async def _run_one_model(
    output_dir:    str,
    model_tag:     str,       # 用于文件命名，如 "gemini" / "gpt-4o-mini"
    model_name:    Optional[str],  # 传给 LLM API 的模型字符串
    biases:        List[str],
    layers:        List[str],
    interventions: List[str],
    repeats_solo:  int,
    repeats_mas:   int,
) -> List[AttributionDecomposition]:
    """
    对单个模型跑完整实验，返回该模型的归因分解列表。
    文件名格式：b2_{bias}_{layer}_{intervention}_{model_tag}.json
    """
    tag_suffix = f"_{model_tag}" if model_tag else ""

    # all_results[bias][layer_str][intervention_str] = InterventionResult
    all_results: Dict[str, Dict[str, Dict[str, InterventionResult]]] = {}
    all_attrs:   List[AttributionDecomposition] = []

    model_display = model_name or ".env 默认"
    print(f"\n{'▶'*3} 模型: {model_display} (tag={model_tag or '无'})")

    for bias in biases:
        all_results[bias] = {}
        runner = RUNNERS[bias]
        rounds = DEFAULT_ROUNDS[bias]

        for layer_str in layers:
            layer   = ExperimentLayer(layer_str)
            topo    = LAYER_TOPOLOGY_MAP[layer]
            is_topo = layer in (ExperimentLayer.MAS_STAR, ExperimentLayer.MAS_CHAIN)

            active_intvs = (
                [i for i in TOPO_INTERVENTIONS if i.value in interventions]
                if is_topo else
                [Intervention(i) for i in interventions]
            )
            reps = (
                TOPO_REPEATS[bias] if is_topo else
                (repeats_solo if layer == ExperimentLayer.SOLO else repeats_mas)
            )

            all_results[bias][layer_str] = {}

            for intv in active_intvs:
                # 文件名含 model_tag，不同模型结果互不覆盖
                path = os.path.join(
                    output_dir,
                    f"b2_{bias}_{layer_str}_{intv.value}{tag_suffix}.json",
                )
                existing = _load(path)
                if existing is not None:
                    print(f"  [SKIP] {bias} | {layer_str} | {intv.value} | {model_display}")
                    all_results[bias][layer_str][intv.value] = existing
                    continue

                print(f"\n  >>> {bias} | {layer_str} | {intv.value} "
                      f"topo={topo.value if topo else 'N/A'} reps={reps} model={model_display}")
                t0 = time.time()

                ir = await runner(
                    intervention=intv, layer=layer, topology=topo,
                    num_rounds=rounds, num_agents=4,
                    num_repeats=reps, model=model_name,
                )

                print(f"    n={ir.n} mean_dev={ir.mean_dev:.4f} "
                      f"EAD={ir.knows_but_deviates_rate:.2f} "
                      f"耗时={time.time()-t0:.0f}s")
                _save(path, ir)
                all_results[bias][layer_str][intv.value] = ir

    # 归因分解
    print(f"\n  {'─'*50}")
    print(f"  归因分解（{model_display}）")
    print(f"  {'─'*50}")

    for bias in biases:
        for layer_str in layers:
            layer = ExperimentLayer(layer_str)
            topo  = LAYER_TOPOLOGY_MAP[layer]
            res   = all_results.get(bias, {}).get(layer_str, {})
            if not res:
                continue
            attr = _compute_attribution(res, bias, layer_str,
                                        topology=topo.value if topo else None)
            _print_attr(attr)

            # 归因文件也加 model_tag
            name = f"b2_attribution_{attr.bias}_{attr.layer}"
            if attr.topology:
                name += f"_{attr.topology}"
            name += f"{tag_suffix}.json"
            with open(os.path.join(output_dir, name), "w", encoding="utf-8") as f:
                json.dump(attr.to_dict(), f, ensure_ascii=False, indent=2)

            all_attrs.append(attr)

    return all_attrs


# ══════════════════════════════════════════════════════════════════
# 主调度（支持多模型）
# ══════════════════════════════════════════════════════════════════

async def run_block2(
    output_dir:       str,
    biases:           List[str],
    layers:           List[str],
    interventions:    List[str],
    repeats_solo:     int,
    repeats_mas:      int,
    models:           List[Optional[str]],   # [(model_name, model_tag), ...]
    model_tags:       List[str],
    validation_only:  bool = False,
) -> None:
    os.makedirs(output_dir, exist_ok=True)

    # validation_only 模式自动限制实验范围
    if validation_only:
        layers        = VALIDATION_LAYERS
        interventions = VALIDATION_INTERVENTIONS
        repeats_solo  = VALIDATION_REPEATS
        repeats_mas   = VALIDATION_REPEATS
        print(f"[验证集模式] layers={layers} interventions={interventions} repeats={VALIDATION_REPEATS}")

    # 多模型循环
    all_model_attrs: Dict[str, List[AttributionDecomposition]] = {}

    for model_name, model_tag in zip(models, model_tags):
        attrs = await _run_one_model(
            output_dir    = output_dir,
            model_tag     = model_tag,
            model_name    = model_name,
            biases        = biases,
            layers        = layers,
            interventions = interventions,
            repeats_solo  = repeats_solo,
            repeats_mas   = repeats_mas,
        )
        all_model_attrs[model_tag or "default"] = attrs

    # 跨模型一致性分析（≥2 个模型时输出）
    if len(all_model_attrs) >= 2:
        print_cross_model_consistency(all_model_attrs)
        save_cross_model_summary(output_dir, all_model_attrs)

    # 全局汇总（所有模型合并）
    all_attrs = [a for attrs in all_model_attrs.values() for a in attrs]
    _save_summary(output_dir, all_attrs)

    # 汇总表格
    print("\n\n" + "="*60 + "\nBlock 2 完成 — 归因汇总\n" + "="*60)
    print(f"{'模型':20s} {'偏差':15s} {'Layer':10s} {'Topo':10s} "
          f"{'主归因':6s} {'R%':5s} {'I%':5s} {'A%':5s} {'可加性':6s}")
    print("-"*90)
    for model_tag, attrs in all_model_attrs.items():
        for a in attrs:
            print(f"{model_tag:20s} {a.bias:15s} {a.layer:10s} {a.topology or '—':10s} "
                  f"{a.primary_layer:6s} {a.r_pct:5.0f} {a.i_pct:5.0f} {a.a_pct:5.0f} "
                  f"{a.additivity_ratio:6.3f}")
    print(f"\n结果已保存至: {output_dir}/")


# ══════════════════════════════════════════════════════════════════
# CLI 入口
# ══════════════════════════════════════════════════════════════════

def main() -> None:
    p = argparse.ArgumentParser(
        description="Block 2 归因实验",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例：
  # Gemini 主模型完整实验
  python -m experiments.block2_attribution --models gemini-2.0-flash --output block2_results

  # 多模型：Gemini 主模型 + GPT/Claude 验证集
  python -m experiments.block2_attribution \\
      --models gemini-2.0-flash gpt-4o-mini claude-haiku-4-5-20251001 \\
      --primary-model gemini-2.0-flash \\
      --output block2_results

  # GPT 单独跑验证集（不跑完整矩阵）
  python -m experiments.block2_attribution \\
      --models gpt-4o-mini --validation-only --output block2_results

  # 调试：单偏差 + 关键条件
  python -m experiments.block2_attribution \\
      --models gemini-2.0-flash --bias anchoring \\
      --interventions C0 C1 C4 --layers solo --repeats-solo 3

  # 快速验证（连通性检查）
  python -m experiments.block2_attribution --quick
        """,
    )
    p.add_argument(
        "--models", nargs="+", default=None,
        help="LLM 模型名称列表（空格分隔）。不指定则使用 .env 中的 LLM_MODEL。"
             "例: --models gemini-2.0-flash gpt-4o-mini claude-haiku-4-5-20251001",
    )
    p.add_argument(
        "--primary-model", default=None,
        help="主模型名称（跑完整矩阵）。其余模型自动使用验证集模式（Solo × C0/C1/C4）。"
             "不指定则所有模型跑相同配置。",
    )
    p.add_argument(
        "--validation-only", action="store_true",
        help="验证集模式：强制 Solo × C0/C1/C4 × 8 repeats（适用于 GPT/Claude 验证）",
    )
    p.add_argument("--bias", nargs="+",
                   choices=["anchoring", "fairness", "herding", "loss_aversion"],
                   default=["anchoring", "fairness", "herding", "loss_aversion"])
    p.add_argument("--layers", nargs="+",
                   choices=["solo", "mas_full_mesh", "mas_star", "mas_chain"],
                   default=["solo", "mas_full_mesh", "mas_star", "mas_chain"])
    p.add_argument("--interventions", nargs="+",
                   choices=["C0", "C1", "C2", "C3", "C4", "CRA", "CIA"],
                   default=["C0", "C1", "C2", "C3", "C4"])
    p.add_argument("--repeats-solo", type=int, default=DEFAULT_REPEATS)
    p.add_argument("--repeats-mas",  type=int, default=DEFAULT_REPEATS)
    p.add_argument("--output",  default="block2_results")
    p.add_argument("--quick",   action="store_true",
                   help="快速验证：anchoring × solo × C0/C1/C4 × 3 reps（连通性检查）")
    args = p.parse_args()

    # ── 快速验证模式 ─────────────────────────────────────────────
    if args.quick:
        print("=== 快速验证模式 ===")
        args.bias             = ["anchoring"]
        args.layers           = ["solo"]
        args.interventions    = ["C0", "C1", "C4"]
        args.repeats_solo     = 3
        args.repeats_mas      = 3
        args.validation_only  = False
        args.primary_model    = None

    # ── 解析模型列表和 tag ────────────────────────────────────────
    if args.models:
        model_names = args.models
    else:
        model_names = [None]   # None = 使用 .env 默认

    # model_tag：用于文件命名，取模型名最后一段（去掉版本号）
    def _make_tag(name: Optional[str]) -> str:
        if not name:
            return ""
        # 取最后一个 "/" 或 "-" 分隔的关键词，截断到 20 字符
        tag = name.replace("/", "_").replace(":", "_")
        return tag[:30]

    model_tags = [_make_tag(m) for m in model_names]

    # ── primary_model 逻辑：其余模型强制验证集 ───────────────────
    # 如果指定了 --primary-model，非主模型自动用验证集配置，独立跑
    primary = args.primary_model
    if primary and len(model_names) > 1 and not args.validation_only:
        # 先跑主模型（完整矩阵）
        primary_idx = model_names.index(primary) if primary in model_names else 0
        primary_name = model_names[primary_idx]
        primary_tag  = model_tags[primary_idx]

        # 验证模型（其余）
        val_names = [m for i, m in enumerate(model_names) if i != primary_idx]
        val_tags  = [t for i, t in enumerate(model_tags)  if i != primary_idx]

        print(f"Block 2 归因实验（多模型模式）\n"
              f"  主模型:    {primary_name} → 完整矩阵\n"
              f"  验证模型:  {val_names} → 验证集 (Solo × C0/C1/C4 × {VALIDATION_REPEATS} reps)\n"
              f"  偏差:      {args.bias}\n"
              f"  输出目录:  {args.output}\n")

        async def _run_all():
            all_model_attrs: Dict[str, List[AttributionDecomposition]] = {}

            # 主模型：完整矩阵
            attrs = await _run_one_model(
                output_dir=args.output, model_tag=primary_tag,
                model_name=primary_name, biases=args.bias,
                layers=args.layers, interventions=args.interventions,
                repeats_solo=args.repeats_solo, repeats_mas=args.repeats_mas,
            )
            all_model_attrs[primary_tag or "primary"] = attrs

            # 验证模型：验证集
            for vname, vtag in zip(val_names, val_tags):
                vattrs = await _run_one_model(
                    output_dir=args.output, model_tag=vtag,
                    model_name=vname, biases=args.bias,
                    layers=VALIDATION_LAYERS,
                    interventions=VALIDATION_INTERVENTIONS,
                    repeats_solo=VALIDATION_REPEATS, repeats_mas=VALIDATION_REPEATS,
                )
                all_model_attrs[vtag or vname or "val"] = vattrs

            # 跨模型对比
            if len(all_model_attrs) >= 2:
                print_cross_model_consistency(all_model_attrs)
                save_cross_model_summary(args.output, all_model_attrs)

            all_attrs = [a for attrs in all_model_attrs.values() for a in attrs]
            _save_summary(args.output, all_attrs)

            print("\n\n" + "="*60 + "\nBlock 2 完成 — 归因汇总\n" + "="*60)
            print(f"{'模型':30s} {'偏差':15s} {'Layer':10s} {'主归因':6s} "
                  f"{'R%':5s} {'I%':5s} {'A%':5s}")
            print("-"*85)
            for model_tag, mattrs in all_model_attrs.items():
                for a in mattrs:
                    print(f"{model_tag:30s} {a.bias:15s} {a.layer:10s} "
                          f"{a.primary_layer:6s} {a.r_pct:5.0f} {a.i_pct:5.0f} {a.a_pct:5.0f}")
            print(f"\n结果已保存至: {args.output}/")

        asyncio.run(_run_all())
        return

    # ── 统一配置（所有模型相同参数）────────────────────────────
    print(f"Block 2 归因实验\n"
          f"  模型:      {model_names}\n"
          f"  偏差:      {args.bias}\n"
          f"  层:        {args.layers}\n"
          f"  干预:      {args.interventions}\n"
          f"  Solo/MAS repeats: {args.repeats_solo}/{args.repeats_mas}\n"
          f"  验证集模式: {args.validation_only}\n"
          f"  输出目录:  {args.output}\n")

    asyncio.run(run_block2(
        output_dir      = args.output,
        biases          = args.bias,
        layers          = args.layers,
        interventions   = args.interventions,
        repeats_solo    = args.repeats_solo,
        repeats_mas     = args.repeats_mas,
        models          = model_names,
        model_tags      = model_tags,
        validation_only = args.validation_only,
    ))


if __name__ == "__main__":
    main()
