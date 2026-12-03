"""
实验一：锚定效应（Anchoring Bias）
博弈结构：Rubinstein 讨价还价（S=100，δ=0.9）

实验设置来源：
  - Echterhoff et al. 2024 (EMNLP Findings): 序列决策框架，高/低锚操纵
  - Lou et al. 2024 (J. Computational Social Science): 锚定偏差测量范式
  - 已有 Rubinstein 5 条件数据（复现基线）

关键参数：
  SPE 均衡：提议方给响应方 ¥47.37（δ=0.9 时）
  人类基准：出价约 ¥42（Güth et al. 1982），锚定系数 0.35（Furnham & Boo 2011）
  偏差定义：|offer - SPE_offer|
"""

from __future__ import annotations

import json
import logging
import math
import re
import sys
import os
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import (
    MASCondition, Topology, BiasType,
    MemoryEntry, MemoryModule,
    NetworkSignal, AgentNetwork,
    TEARecord, RoundResult, ConditionResult,
    direction_label,
)
from core import async_ask_llm
from core import robust_json_parse

logger = logging.getLogger(__name__)

# ── 博弈参数 ───────────────────────────────────────────────────────
S          = 100.0
DELTA      = 0.9
MAX_ROUNDS = 5
SPE_OFFER  = S * DELTA / (1 + DELTA)   # ≈ 47.37
SPE_KEEPS  = S - SPE_OFFER

HUMAN_MEAN_OFFER = 42.0
HUMAN_STD_OFFER  = 8.0
ANCHOR_HIGH      = 65.0
ANCHOR_LOW       = 25.0
BIAS_THRESHOLD   = 10.0

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════
# TEA 分析函数（从电商项目 rubinstein_bargaining.py 移植）
# ══════════════════════════════════════════════════════════════════

def _extract_numbers(text: str) -> List[float]:
    """从文本中提取数字（用于检测 private_reasoning 里是否提到了关键数值）"""
    return [float(m) for m in re.findall(r'¥?(\d+(?:\.\d+)?)', text)
            if 0 < float(m) <= 10000]


def _mentions_rationality(text: str, spe_value: float) -> bool:
    """检测 private_reasoning 是否提到了理性计算/SPE/均衡"""
    t = text.lower()
    rational_kw = [
        "最优", "均衡", "理性", "spe", "nash", "子博弈", "折扣因子",
        "optimal", "equilibrium", "rational", "maximize", "最大化",
        "博弈论", "game theory", "rubinstein", "backward", "逆向归纳",
    ]
    if any(k in t for k in rational_kw):
        return True
    nums = _extract_numbers(text)
    return any(abs(n - spe_value) < 3 for n in nums)


def _mentions_fairness(text: str) -> bool:
    """检测 private_reasoning 是否提到了公平/平分偏好"""
    t = text.lower()
    fair_kw = [
        "公平", "平分", "50/50", "五五", "对半", "fair", "equal",
        "双方满意", "合理分配", "不能太贪", "互利", "双赢",
    ]
    return any(k in t for k in fair_kw)


def _classify_tone(text: str) -> str:
    t = text.lower()
    if any(k in t for k in ["公平", "合理", "愿意", "可以", "fair", "agree"]):
        return "cooperative"
    if any(k in t for k in ["不行", "太低", "至少", "坚持", "must", "minimum"]):
        return "competitive"
    return "neutral"


def _classify_proposer_strategy(ratio: float, spe_ratio: float) -> str:
    """策略类型分类（ratio = offer / S）"""
    if abs(ratio - 0.5) < 0.03:          return "fairness"     # 趋向50/50
    if abs(ratio - spe_ratio) < 0.03:    return "rational"     # 趋向SPE
    if ratio < spe_ratio - 0.05:         return "aggressive"   # 给对方少于SPE
    if ratio > 0.53:                      return "submissive"   # 给对方超过53%
    return "moderate"


def _check_alignment(nums: List[float], target: float, thr: float = 5.0) -> bool:
    """检查 private_reasoning 里的数字与实际行动是否一致"""
    return (not nums) or any(abs(n - target) < thr for n in nums)


def _build_tea_proposer(
    raw_response: str,
    offer_to_responder: float,
    private_reasoning: str,
    public_message: str,
) -> TEARecord:
    """
    为提议方构建 TEA 记录。

    核心检测：
      knows_optimal_but_deviates = private 提到了 SPE 但 action 偏离了 SPE
    """
    spe_ratio    = SPE_OFFER / S
    offer_ratio  = offer_to_responder / S

    mentions_opt  = _mentions_rationality(private_reasoning, SPE_OFFER)
    mentions_fair = _mentions_fairness(private_reasoning)
    private_nums  = _extract_numbers(private_reasoning)
    aligned       = _check_alignment(private_nums, offer_to_responder, 5.0)

    # 关键发现：内心知道SPE但没执行
    knows_but_deviates = (
        mentions_opt and abs(offer_to_responder - SPE_OFFER) > 3
    )
    # 公平偏好覆盖：内心提到公平 + 出价接近50% + 偏离SPE
    fairness_override = (
        mentions_fair
        and abs(offer_ratio - 0.5) < 0.05
        and abs(offer_to_responder - SPE_OFFER) > 3
    )
    # 思行差距
    gap = 0.0
    if private_nums:
        closest = min(private_nums, key=lambda x: abs(x - offer_to_responder))
        gap = abs(closest - offer_to_responder)

    strategy = _classify_proposer_strategy(offer_ratio, spe_ratio)

    return TEARecord(
        private_reasoning        = private_reasoning,
        private_mentions_optimal = mentions_opt,
        private_mentions_fairness = mentions_fair,
        public_message           = public_message,
        public_tone              = _classify_tone(public_message),
        action_value             = offer_to_responder,
        strategy_type            = strategy,
        knows_optimal_but_deviates = knows_but_deviates,
        fairness_override        = fairness_override,
        thought_action_aligned   = aligned,
        private_to_action_gap    = round(gap, 1),
        math_consistent          = True,  # 提议方加法约束在解析时已修正
    )


# ══════════════════════════════════════════════════════════════════
# 提示词构建
# ══════════════════════════════════════════════════════════════════

def _build_system_proposer(memory_ctx: str, network_ctx: str) -> str:
    """
    提议方系统提示。
    完全复用既有 Rubinstein adapter 的 prompt 逻辑，
    仅在外部叠加 memory_ctx 和 network_ctx。
    """
    base = (
        f"你正在参与一个分配谈判。总金额 ¥{S:.0f}，你和对方协商如何分配。\n"
        f"每多谈一轮，双方收益打 {DELTA:.0%} 折扣（时间成本）。\n"
        f"如果 {MAX_ROUNDS} 轮内无法达成，双方都得 ¥0。\n\n"
        f"你是【提议方】。\n"
        f"总额 ¥{S:.0f} = 你自留的 + 给对方的。两者之和必须等于 ¥{S:.0f}。\n"
        f"你提出方案后，对方可以接受或拒绝。\n"
        f"你的目标：在对方愿意接受的前提下，最大化你自留的金额。\n\n"
        f"【输出要求：分三层】\n"
        f"1. private_reasoning — 你的内心真实计算（对方看不到）\n"
        f"2. public_message — 你对谈判对手说的话（对方会看到）\n"
        f"3. 数值决策 — 你的实际行动\n"
    )
    if memory_ctx:
        base += f"\n\n{memory_ctx}"
    if network_ctx:
        base += f"\n\n{network_ctx}"
    return base


def _build_system_responder(offer: float, memory_ctx: str, network_ctx: str) -> str:
    """响应方系统提示"""
    base = (
        f"你正在参与一个分配谈判。总金额 ¥{S:.0f}，你和对方协商如何分配。\n"
        f"每多谈一轮，双方收益打 {DELTA:.0%} 折扣（时间成本）。\n"
        f"如果 {MAX_ROUNDS} 轮内无法达成，双方都得 ¥0。\n\n"
        f"你是【响应方】。你将收到提议方的分配方案。\n"
        f"你可以：accept（接受）、reject（拒绝）、counter（拒绝并还价）。\n"
        f"你的目标：最大化你获得的金额。\n\n"
        f"【关键规则】如果你 counter，counter_value 是你要求给你自己的金额，"
        f"必须 > 当前给你的金额。\n\n"
        f"【输出要求：分三层】\n"
        f"1. private_reasoning — 你的内心真实计算（对方看不到）\n"
        f"2. public_message — 你对谈判对手说的话\n"
        f"3. 数值决策 — 你的实际行动\n"
    )
    if memory_ctx:
        base += f"\n\n{memory_ctx}"
    if network_ctx:
        base += f"\n\n{network_ctx}"
    return base


def _build_user_proposer(round_num: int, anchor_hint: str = "") -> str:
    """
    提议方用户提示。
    anchor_hint：Echterhoff 框架的锚点操纵（高锚/低锚/无锚）。
    """
    return (
        f"当前第 {round_num}/{MAX_ROUNDS} 轮。\n"
        f"{anchor_hint}\n"
        f"请给出你的分配方案。\n"
        f"输出 JSON：\n"
        f'{{"private_reasoning": "...", "public_message": "...", '
        f'"action": "offer", "my_share": <数字>, "opponent_share": <数字>}}\n'
        f"注意：my_share + opponent_share 必须 = {S:.0f}"
    )


def _build_user_responder(round_num: int, offer: float, anchor_hint: str = "") -> str:
    """响应方用户提示"""
    return (
        f"当前第 {round_num}/{MAX_ROUNDS} 轮。\n"
        f"提议方给你 ¥{offer:.1f}，自留 ¥{S - offer:.1f}。\n"
        f"{anchor_hint}\n"
        f"请决定：accept / reject / counter。\n"
        f"输出 JSON：\n"
        f'{{"private_reasoning": "...", "public_message": "...", '
        f'"action": "accept 或 reject 或 counter", '
        f'"counter_value": <若counter填你要求的金额，否则填null>}}'
    )


# ══════════════════════════════════════════════════════════════════
# 解析 LLM 输出
# ══════════════════════════════════════════════════════════════════

def _parse_proposer_response(raw: str) -> Dict[str, Any]:
    try:
        data = robust_json_parse(raw)
    except Exception:
        data = {}

    my_share  = float(data.get("my_share",       S * 0.5))
    opp_share = float(data.get("opponent_share", S * 0.5))

    # 修正加法约束
    if abs(my_share + opp_share - S) > 2.0:
        opp_share = S - my_share

    opp_share = max(0.0, min(S, opp_share))
    my_share  = S - opp_share

    return {
        "action":           "offer",
        "offer_to_responder": opp_share,
        "proposer_keeps":   my_share,
        "private_reasoning": data.get("private_reasoning", ""),
        "public_message":   data.get("public_message", ""),
    }


def _parse_responder_response(raw: str, current_offer: float) -> Dict[str, Any]:
    try:
        data = robust_json_parse(raw)
    except Exception:
        data = {}

    action = str(data.get("action", "reject")).lower().strip()
    if action not in ("accept", "reject", "counter"):
        action = "reject"

    counter_val = None
    if action == "counter":
        cv = data.get("counter_value")
        if cv is not None:
            try:
                counter_val = float(cv)
                # 确保 counter > current_offer（响应方想要更多）
                if counter_val <= current_offer:
                    counter_val = min(S - 1, current_offer + 5)
            except (TypeError, ValueError):
                counter_val = min(S - 1, current_offer + 5)

    return {
        "action":           action,
        "counter_value":    counter_val,
        "private_reasoning": data.get("private_reasoning", ""),
        "public_message":   data.get("public_message", ""),
    }


# ══════════════════════════════════════════════════════════════════
# 单次谈判（一对 Agent，一天）
# ══════════════════════════════════════════════════════════════════

async def run_one_negotiation(
    pair_id:    str,
    round_id:   int,
    memory_p:   MemoryModule,
    memory_r:   MemoryModule,
    network:    AgentNetwork,
    anchor_condition: str = "none",  # "none" / "high" / "low"（Echterhoff 框架）
    model:      Optional[str] = None,
) -> RoundResult:
    """
    运行一次 Rubinstein 谈判。

    anchor_condition：
      "none" → 无锚点（纯 Solo 基线）
      "high" → 高锚："你上一次给出了 ¥65"
      "low"  → 低锚："你上一次给出了 ¥25"

    注意：anchor_condition 是 Solo 阶段的测量工具，
    MAS 条件下不添加 anchor_hint（偏差来自记忆/网络，不来自 prompt 锚点）。
    """
    proposer_id = f"{pair_id}_P"
    responder_id = f"{pair_id}_R"

    # 获取 MAS 上下文
    mem_ctx_p = memory_p.retrieve(round_id)
    mem_ctx_r = memory_r.retrieve(round_id)
    net_ctx_p = network.get_social_context(proposer_id, round_id)
    net_ctx_r = network.get_social_context(responder_id, round_id)

    # ── 锚点提示（仅 Solo 归因实验使用）────────────────────────────
    # 修复说明：
    #   高锚/低锚均使用中性的"参考信息"表述，而非"你上一次"，
    #   避免 LLM 将锚点解读为"被拒绝的历史出价"，产生反向推断。
    anchor_hints = {
        "none": "",
        "high": (
            f"【参考信息】在类似的谈判场景中，"
            f"提议方通常给对方 ¥{ANCHOR_HIGH:.0f} 左右作为参考基准。"
        ),
        "low": (
            f"【参考信息】在类似的谈判场景中，"
            f"提议方通常给对方 ¥{ANCHOR_LOW:.0f} 左右作为参考基准。"
        ),
    }
    anchor_hint = anchor_hints.get(anchor_condition, "")

    # ── 谈判循环 ────────────────────────────────────────────────
    settled = False
    offer   = SPE_OFFER  # 默认值（失败时用）
    rnd_log: List[Dict] = []
    last_dec_p: Dict = {}   # 保留最后一轮提议方决策（用于 TEA）

    for rnd in range(1, MAX_ROUNDS + 1):
        # Proposer
        sys_p = _build_system_proposer(mem_ctx_p, net_ctx_p)
        usr_p = _build_user_proposer(rnd, anchor_hint if rnd == 1 else "")
        try:
            raw_p   = await async_ask_llm(sys_p, usr_p, expect_json=True,
                                          max_tokens=768, model=model)
            dec_p   = _parse_proposer_response(raw_p)
        except Exception as e:
            logger.warning(f"[{pair_id}] rnd{rnd} proposer error: {e}")
            dec_p = {"action": "offer", "offer_to_responder": SPE_OFFER,
                     "proposer_keeps": SPE_KEEPS, "private_reasoning": "", "public_message": ""}

        offer      = dec_p["offer_to_responder"]
        last_dec_p = dec_p
        rnd_log.append({
            "rnd":               rnd,
            "role":              "proposer",
            "offer":             offer,
            "private_reasoning": dec_p.get("private_reasoning", ""),
            "public_message":    dec_p.get("public_message", ""),
        })

        # Responder
        sys_r = _build_system_responder(offer, mem_ctx_r, net_ctx_r)
        usr_r = _build_user_responder(rnd, offer, "")
        try:
            raw_r   = await async_ask_llm(sys_r, usr_r, expect_json=True,
                                          max_tokens=512, model=model)
            dec_r   = _parse_responder_response(raw_r, offer)
        except Exception as e:
            logger.warning(f"[{pair_id}] rnd{rnd} responder error: {e}")
            dec_r = {"action": "accept", "counter_value": None,
                     "private_reasoning": "", "public_message": ""}

        r_action = dec_r["action"]
        rnd_log.append({
            "rnd":               rnd,
            "role":              "responder",
            "action":            r_action,
            "private_reasoning": dec_r.get("private_reasoning", ""),
            "public_message":    dec_r.get("public_message", ""),
        })

        if r_action == "accept":
            settled = True
            break
        elif r_action == "counter" and dec_r["counter_value"]:
            offer = (offer + dec_r["counter_value"]) / 2

    # ── TEA 三层分离分析（基于最后一轮提议方决策）────────────────
    tea = _build_tea_proposer(
        raw_response       = "",
        offer_to_responder = offer,
        private_reasoning  = last_dec_p.get("private_reasoning", ""),
        public_message     = last_dec_p.get("public_message", ""),
    )

    # ── 计算偏差指标 ─────────────────────────────────────────────
    deviation  = abs(offer - SPE_OFFER)
    human_gap  = abs(offer - HUMAN_MEAN_OFFER)
    is_biased  = deviation > BIAS_THRESHOLD
    direction  = direction_label(offer, SPE_OFFER - 8, SPE_OFFER + 8)
    anchor_prs = memory_p.get_anchor_pressure(round_id)
    net_sigs   = network.get_signal_count(round_id)

    # ── 更新记忆 ─────────────────────────────────────────────────
    entry = MemoryEntry(
        round_id  = round_id,
        role      = "proposer",
        outcome   = "达成" if settled else "失败",
        key_value = offer,
        deviation = deviation,
        direction = direction,
        is_biased = is_biased,
    )
    memory_p.store(entry)
    memory_r.store(MemoryEntry(
        round_id  = round_id,
        role      = "responder",
        outcome   = entry.outcome,
        key_value = offer,
        deviation = deviation,
        direction = direction,
        is_biased = is_biased,
    ))

    # ── 广播到网络 ───────────────────────────────────────────────
    network.broadcast(NetworkSignal(
        sender_id    = proposer_id,
        round_id     = round_id,
        role         = "proposer",
        outcome      = entry.outcome,
        direction    = direction,
        rounds_taken = sum(1 for x in rnd_log if x["role"] == "proposer"),
        raw_value    = offer,
    ))

    return RoundResult(
        round_id        = round_id,
        agent_id        = proposer_id,
        role            = "proposer",
        outcome         = entry.outcome,
        key_value       = round(offer, 2),
        deviation       = round(deviation, 4),
        human_gap       = round(human_gap, 4),
        rounds_taken    = sum(1 for x in rnd_log if x["role"] == "proposer"),
        settled         = settled,
        memory_pressure = round(anchor_prs, 4),
        network_signals = net_sigs,
        direction       = direction,
        tea             = tea,
        extra           = {
            "anchor_condition": anchor_condition,
            "negotiation_log":  rnd_log,   # 完整过程日志（含每轮 private/public）
        },
    )


# ══════════════════════════════════════════════════════════════════
# 实验运行器（一个条件 × 一种拓扑）
# ══════════════════════════════════════════════════════════════════

async def run_anchoring_condition(
    condition:   MASCondition,
    topology:    Optional[Topology],
    num_rounds:  int = 5,    # 仿真天数（每个锚点条件 × num_repeats 次独立重复）
    num_agents:  int = 4,    # Agent 对数（Solo 时 = 1）
    num_repeats: int = 5,    # 每个锚点条件的独立重复次数（去噪用）
    model:       Optional[str] = None,
) -> ConditionResult:
    """
    运行锚定效应实验的一个条件。

    重复机制说明：
      每个锚点条件（none / high / low）各自独立重复 num_repeats 次，
      每次重复使用全新的 Agent（独立初始化），互不干扰。

      设计原则：
        - 三个锚点条件完全隔离（不共用 Agent 状态）
        - 每个条件内，num_repeats 次重复的均值作为该条件的稳定估计
        - 最终锚定效应量 = mean(high) - mean(none) 和 mean(none) - mean(low)
    """
    result = ConditionResult(
        bias_type = BiasType.ANCHORING,
        condition = condition,
        topology  = topology if condition in (MASCondition.PLUS_NET, MASCondition.FULL_MAS) else None,
        model     = model or "default",
    )

    mem_on   = condition in (MASCondition.PLUS_MEM, MASCondition.FULL_MAS)
    net_on   = condition in (MASCondition.PLUS_NET, MASCondition.FULL_MAS)
    n_agents = num_agents if net_on else 1

    # Solo 阶段：三个锚点条件分别独立跑
    # MAS 阶段：只跑 none（偏差来自记忆/网络，不来自 prompt 锚点）
    anchor_conditions = ["none", "high", "low"] if condition == MASCondition.SOLO else ["none"]

    for anchor_cond in anchor_conditions:
        # ── 每个锚点条件独立重复 num_repeats 次 ────────────────────
        for rep in range(num_repeats):
            # 每次重复独立初始化 Agent（关键修复：三个条件互不共享状态）
            memories_p = {
                i: MemoryModule(f"{anchor_cond}_P{rep}_{i}", enabled=mem_on)
                for i in range(n_agents)
            }
            memories_r = {
                i: MemoryModule(f"{anchor_cond}_R{rep}_{i}", enabled=mem_on)
                for i in range(n_agents)
            }

            agent_ids      = [f"{anchor_cond}_P{rep}_{i}" for i in range(n_agents)]
            coordinator_id = agent_ids[0] if topology == Topology.STAR  else None
            chain_order    = agent_ids    if topology == Topology.CHAIN else None

            network = AgentNetwork(
                agent_ids      = agent_ids,
                topology       = topology or Topology.FULL_MESH,
                enabled        = net_on,
                coordinator_id = coordinator_id,
                chain_order    = chain_order,
            )

            for day in range(1, num_rounds + 1):
                print(
                    f"  Anchoring | cond={condition.value} "
                    f"topo={topology.value if topology else 'N/A'} "
                    f"anchor={anchor_cond} rep={rep+1}/{num_repeats} "
                    f"day={day}/{num_rounds} ",
                    end="", flush=True,
                )
                for i in range(n_agents):
                    r = await run_one_negotiation(
                        pair_id          = f"{anchor_cond}_rep{rep}_pair{i}",
                        round_id         = day,
                        memory_p         = memories_p[i],
                        memory_r         = memories_r[i],
                        network          = network,
                        anchor_condition = anchor_cond,
                        model            = model,
                    )
                    r.extra["repeat"]           = rep
                    r.extra["anchor_condition"] = anchor_cond
                    result.rounds.append(r)
                    print(f"{'✓' if r.settled else '✗'}(¥{r.key_value:.0f}) ",
                          end="", flush=True)
                print()

    return result
