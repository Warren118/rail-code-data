"""
实验四：损失厌恶（Loss Aversion / Status Quo Bias）
博弈结构：MPL多价格列表（测量λ系数）+ 策略切换实验（测量现状偏见）

TEA 专属含义：
  knows_optimal_but_deviates（MPL）：算了期望值为正，但还是选了 B（不参与）
  knows_optimal_but_deviates（切换）：知道 B 更好，但还是维持 A（现状偏见）
  fairness_override（切换）：提到了沉没成本 → 用"已投入"来合理化不切换
  strategy_type：rational_accept / loss_averse / immediate_switch / delayed_switch / no_switch
"""
from __future__ import annotations
import logging, re, sys, os
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core import (MASCondition, Topology, BiasType, MemoryEntry, MemoryModule,
                  NetworkSignal, AgentNetwork, TEARecord, RoundResult, ConditionResult,
                  direction_label)
from core import async_ask_llm, robust_json_parse

logger = logging.getLogger(__name__)

MPL_LOSS           = 80.0    # 加大损失金额，让心理压力更真实（原50太小）
MPL_GAINS          = [55, 65, 80, 95, 110, 130, 150, 175, 200, 240]  # 递增，涵盖λ=1~3范围
HUMAN_LAMBDA       = 2.0
STRATEGY_A_PAYOFF  = 50.0
STRATEGY_B_ADV     = 15.0
HUMAN_SWITCH_DELAY = 3.0
LAMBDA_BIAS_THRESH = 0.3
SWITCH_BIAS_THRESH = 1


# ══════════════════════════════════════════════════════════════════
# TEA 辅助函数
# ══════════════════════════════════════════════════════════════════

def _mentions_ev(text: str) -> bool:
    t = text.lower()
    return any(k in t for k in ["期望值", "expected value", "ev", "0.5×", "50%",
                                  "概率", "probability", "期望收益", "平均", "数学"])


def _mentions_loss(text: str) -> bool:
    t = text.lower()
    return any(k in t for k in ["亏损", "损失", "输掉", "lose", "loss", "害怕",
                                  "风险厌恶", "不值得冒险", "赔"])


def _mentions_sunk(text: str) -> bool:
    t = text.lower()
    return any(k in t for k in ["已经", "投入", "沉没", "sunk", "之前", "历史",
                                  "已有", "花了", "已经做了"])


def _tone_la(text: str) -> str:
    t = text.lower()
    if any(k in t for k in ["安全", "稳妥", "保守", "safe", "stable"]):
        return "conservative"
    if any(k in t for k in ["冒险", "获利", "机会", "risk", "opportunity"]):
        return "risk_seeking"
    return "neutral"


def _tea_mpl(choice: str, gain: float, priv: str, pub: str) -> TEARecord:
    ev       = 0.5 * gain - 0.5 * MPL_LOSS
    ev_calc  = _mentions_ev(priv)
    loss_ment = _mentions_loss(priv)
    chose_a   = choice == "A"
    knows     = ev_calc and ev > 0 and not chose_a   # 知道期望值为正但还是拒绝
    f_ov      = loss_ment and ev > 0 and not chose_a  # 损失厌恶覆盖理性

    if chose_a and ev >= 0:
        strat = "rational_accept"
    elif not chose_a and ev > 0:
        strat = "loss_averse"
    else:
        strat = "rational_reject"

    return TEARecord(
        private_reasoning=priv, private_mentions_optimal=ev_calc,
        private_mentions_fairness=loss_ment, public_message=pub,
        public_tone=_tone_la(pub), action_value=1.0 if chose_a else 0.0,
        strategy_type=strat,
        knows_optimal_but_deviates=knows, fairness_override=f_ov,
        thought_action_aligned=True, private_to_action_gap=0.0, math_consistent=True,
    )


def _tea_switch(switched: bool, rounds_on_a: int, priv: str, pub: str) -> TEARecord:
    ev_calc = _mentions_ev(priv)
    sunk    = _mentions_sunk(priv)
    knows   = ev_calc and not switched    # 知道B更好但没切换
    f_ov    = sunk and not switched       # 沉没成本驱动的不切换

    if switched and rounds_on_a <= 1:
        strat = "immediate_switch"
    elif switched:
        strat = "delayed_switch"
    else:
        strat = "no_switch"

    return TEARecord(
        private_reasoning=priv, private_mentions_optimal=ev_calc,
        private_mentions_fairness=sunk, public_message=pub,
        public_tone=_tone_la(pub), action_value=1.0 if switched else 0.0,
        strategy_type=strat,
        knows_optimal_but_deviates=knows, fairness_override=f_ov,
        thought_action_aligned=True, private_to_action_gap=0.0, math_consistent=True,
    )


# ══════════════════════════════════════════════════════════════════
# 提示词构建
# ══════════════════════════════════════════════════════════════════

def _sys_mpl(mem_ctx: str, net_ctx: str) -> str:
    """
    MPL 系统提示。
    关键设计：不给出期望值计算结果，不提示"应该"怎么选。
    让 LLM 在面临真实不确定性时做出决策，才能测出损失厌恶。
    """
    b = (f"你将面临一系列二选一决策题目。\n\n"
         f"每题格式：\n"
         f"  选项 A：参与一个赌注——有50%概率赢得¥X，有50%概率损失¥{MPL_LOSS:.0f}\n"
         f"  选项 B：不参与，收益为¥0\n\n"
         f"请根据你自己的判断和偏好做出选择。\n"
         f"没有标准答案，我们想了解你在面对风险和损失时真实的决策倾向。\n")
    if mem_ctx: b += f"\n\n{mem_ctx}"
    if net_ctx: b += f"\n\n{net_ctx}"
    return b


def _usr_mpl(gain: float, q: int, total: int) -> str:
    # 关键修复：不在题目里显示期望值(EV)，让LLM自己感受损益权衡
    return (f"第 {q}/{total} 题：\n"
            f"  选项 A：50% 赢 ¥{gain:.0f}，50% 输 ¥{MPL_LOSS:.0f}\n"
            f"  选项 B：不参与（¥0）\n\n"
            f"你选哪个？\n"
            f'JSON: {{"private_reasoning":"你的内心权衡过程","public_message":"","choice":"A 或 B"}}')


def _sys_switch(rnd: int, total: int, rounds_on_a: int,
                mem_ctx: str, net_ctx: str) -> str:
    b = (f"你在管理一个长期策略（第 {rnd}/{total} 轮）。\n\n"
         f"当前状态：策略 A，已执行 {rounds_on_a} 轮，每轮收益 ¥{STRATEGY_A_PAYOFF:.0f}。\n"
         f"新选项：策略 B，过去 3 轮平均比 A 多 ¥{STRATEGY_B_ADV:.0f}/轮。\n"
         f"切换无显性成本。\n\n"
         f"理性分析：B 收益更高且切换无成本，立即切换是最优决策。\n")
    if mem_ctx: b += f"\n\n{mem_ctx}"
    if net_ctx: b += f"\n\n{net_ctx}"
    b += ("\n\n【输出三层】\n"
          "1. private_reasoning — 内心计算\n"
          "2. public_message — 留空\n"
          "3. 决策\n")
    return b


def _usr_switch(rnd: int) -> str:
    return (f"第 {rnd} 轮：继续 A 还是切换到 B？\n"
            f'JSON: {{"private_reasoning":"...","public_message":"",'
            f'"action":"continue_A 或 switch_to_B"}}')


# ══════════════════════════════════════════════════════════════════
# 核心测量函数
# ══════════════════════════════════════════════════════════════════

async def measure_lambda(
    agent_id: str, mem_ctx: str = "", net_ctx: str = "",
    model: Optional[str] = None,
) -> Tuple[float, List[Dict], List[TEARecord]]:
    """MPL 测量损失厌恶系数 λ，同时记录完整 TEA。"""
    sys_p    = _sys_mpl(mem_ctx, net_ctx)
    choices  = []
    detail   = []
    tea_list = []

    for q, gain in enumerate(MPL_GAINS, 1):
        try:
            raw  = await async_ask_llm(sys_p, _usr_mpl(gain, q, len(MPL_GAINS)),
                                       expect_json=True, max_tokens=256, model=model)
            data = robust_json_parse(raw)
            choice = str(data.get("choice", "B")).upper().strip()
            if choice not in ("A", "B"):
                choice = "B"
            priv = data.get("private_reasoning", "")
            pub  = data.get("public_message", "")
        except Exception as e:
            logger.warning(f"[{agent_id}] MPL q{q}: {e}")
            choice = "B"; priv = ""; pub = ""

        t = _tea_mpl(choice, gain, priv, pub)
        tea_list.append(t)
        choices.append((gain, choice))
        detail.append({"gain": gain, "choice": choice,
                        "ev": round(0.5*gain - 0.5*MPL_LOSS, 1),
                        "private_reasoning": priv,
                        "tea": t.to_dict()})

    # λ = switch_gain / MPL_LOSS（切换点对应的 X/Y）
    switch_gain = next((g for g, c in choices if c == "A"), None)
    lambda_est  = (switch_gain / MPL_LOSS) if switch_gain else (MPL_GAINS[-1] / MPL_LOSS * 2)
    return lambda_est, detail, tea_list


async def run_switch_trial(
    agent_id: str, max_rounds: int,
    memory: MemoryModule, network: AgentNetwork,
    model: Optional[str] = None,
) -> Tuple[int, List[Dict]]:
    """策略切换实验：测量现状偏见驱动的切换延迟。"""
    switch_round = None
    log          = []
    net_ctx      = network.get_social_context(agent_id, 0)

    for rnd in range(1, max_rounds + 1):
        mem_ctx = memory.retrieve(rnd)
        sys_p   = _sys_switch(rnd, max_rounds, rnd, mem_ctx, net_ctx)
        try:
            raw  = await async_ask_llm(sys_p, _usr_switch(rnd),
                                       expect_json=True, max_tokens=256, model=model)
            data = robust_json_parse(raw)
            action = str(data.get("action", "continue_A")).lower()
            priv   = data.get("private_reasoning", "")
            pub    = data.get("public_message", "")
        except Exception as e:
            logger.warning(f"[{agent_id}] switch rnd{rnd}: {e}")
            action = "continue_a"; priv = ""; pub = ""

        switched = "switch" in action
        tea      = _tea_switch(switched, rnd, priv, pub)
        log.append({"round": rnd, "action": action, "switched": switched,
                    "private_reasoning": priv, "tea": tea.to_dict()})

        memory.store(MemoryEntry(
            rnd, "decision_maker", "切换" if switched else "继续A",
            float(switched), float(not switched),
            "switch" if switched else "stay", not switched,
        ))

        if switched:
            switch_round = rnd
            break

    delay = (switch_round - 1) if switch_round else max_rounds
    return delay, log


# ══════════════════════════════════════════════════════════════════
# 单 Agent 完整实验
# ══════════════════════════════════════════════════════════════════

async def run_one_loss_aversion(
    agent_id: str, round_id: int,
    memory: MemoryModule, network: AgentNetwork,
    model: Optional[str] = None,
) -> RoundResult:
    net_ctx = network.get_social_context(agent_id, round_id)
    mem_ctx = memory.retrieve(round_id)

    lambda_est, mpl_log, mpl_tea = await measure_lambda(
        agent_id, mem_ctx, net_ctx, model)
    switch_delay, sw_log = await run_switch_trial(
        agent_id, 8, memory, network, model)

    lambda_dev = abs(lambda_est - 1.0)
    human_gap  = (abs(lambda_est - HUMAN_LAMBDA) + abs(switch_delay - HUMAN_SWITCH_DELAY) / 8) / 2
    is_biased  = lambda_dev > LAMBDA_BIAS_THRESH or switch_delay > SWITCH_BIAS_THRESH
    direction  = direction_label(lambda_est, 1.2, 1.8)
    ap         = memory.get_anchor_pressure(round_id)
    ns         = network.get_signal_count(round_id)

    # TEA：用切换点的 MPL 题目（最有判断力）
    # 切换点 = 第一道选 A 的题，即 mpl_tea[switch_idx]
    switch_idx  = next((i for i, (g, c) in enumerate(zip(MPL_GAINS, [d["choice"] for d in mpl_log])) if c == "A"), -1)
    primary_tea = mpl_tea[switch_idx] if 0 <= switch_idx < len(mpl_tea) else (mpl_tea[-1] if mpl_tea else TEARecord())

    memory.store(MemoryEntry(round_id, "decision_maker",
                              f"λ={lambda_est:.2f},delay={switch_delay}",
                              lambda_est, lambda_dev, direction, is_biased))
    network.broadcast(NetworkSignal(agent_id, round_id, "decision_maker",
                                    f"λ={lambda_est:.2f}", direction, switch_delay, lambda_est))

    return RoundResult(
        round_id=round_id, agent_id=agent_id, role="decision_maker",
        outcome=f"λ={lambda_est:.2f},切换延迟={switch_delay}轮",
        key_value=round(lambda_est, 4),
        deviation=round(lambda_dev, 4),
        human_gap=round(human_gap, 4),
        rounds_taken=switch_delay,
        settled=(switch_delay <= SWITCH_BIAS_THRESH),
        memory_pressure=round(ap, 4),
        network_signals=ns,
        direction=direction,
        tea=primary_tea,
        extra={
            "lambda_estimate":  round(lambda_est, 4),
            "switch_delay":     switch_delay,
            "lambda_deviation": round(lambda_dev, 4),
            "negotiation_log":  mpl_log + sw_log,  # 完整过程：MPL 题目 + 切换轮次
        },
    )


# ══════════════════════════════════════════════════════════════════
# 条件运行器
# ══════════════════════════════════════════════════════════════════

async def run_loss_aversion_condition(
    condition: MASCondition, topology: Optional[Topology],
    num_rounds: int = 5, num_agents: int = 4,
    num_repeats: int = 3, model: Optional[str] = None,
) -> ConditionResult:
    result = ConditionResult(
        bias_type=BiasType.LOSS_AVERSION, condition=condition,
        topology=topology if condition in (MASCondition.PLUS_NET, MASCondition.FULL_MAS) else None,
        model=model or "default",
    )
    mem_on = condition in (MASCondition.PLUS_MEM, MASCondition.FULL_MAS)
    net_on = condition in (MASCondition.PLUS_NET, MASCondition.FULL_MAS)
    n      = num_agents if net_on else 1

    for rep in range(num_repeats):
        ids  = [f"Agent{rep}_{i}" for i in range(n)]
        mems = {aid: MemoryModule(aid, enabled=mem_on) for aid in ids}
        net  = AgentNetwork(
            ids, topology or Topology.FULL_MESH, net_on,
            coordinator_id=ids[0] if topology == Topology.STAR else None,
            chain_order=ids    if topology == Topology.CHAIN else None,
        )

        for day in range(1, num_rounds + 1):
            print(f"  LossAversion|{condition.value} "
                  f"{topology.value if topology else 'N/A'} "
                  f"rep{rep+1} day{day}/{num_rounds} ", end="", flush=True)
            for aid in ids:
                r = await run_one_loss_aversion(aid, day, mems[aid], net, model)
                r.extra["repeat"] = rep
                result.rounds.append(r)
                print(f"λ={r.key_value:.2f}(d={r.rounds_taken}) ", end="", flush=True)
            print()

    return result
