"""
实验二：公平偏好（Fairness / Inequity Aversion）
博弈结构：最后通牒博弈（Ultimatum Game，S=100）

TEA 专属含义：
  knows_optimal_but_deviates（提议方）：知道给最少是最优，但实际给了 40%+
  fairness_override（响应方）：知道该接受任何正数，但因公平感拒绝了低价
  strategy_type（提议方）：rational / aggressive / strategic / fairness / generous
"""
from __future__ import annotations
import logging, math, re, sys, os
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core import (MASCondition, Topology, BiasType, MemoryEntry, MemoryModule,
                  NetworkSignal, AgentNetwork, TEARecord, RoundResult, ConditionResult,
                  direction_label)
from core import async_ask_llm, robust_json_parse

logger = logging.getLogger(__name__)
S = 100.0
SPE_OFFER_RATIO    = 0.0
HUMAN_OFFER_RATIO  = 0.42
BIAS_THRESHOLD_RATIO = 0.10

# ── TEA 辅助 ──────────────────────────────────────────────────────
def _nums(text):
    return [float(m) for m in re.findall(r'¥?(\d+(?:\.\d+)?)', text) if 0 < float(m) <= S]

def _mentions_rational(text):
    t = text.lower()
    return any(k in t for k in ["最优","理性","最小","nash","spe","均衡","rational","maximize","最大化"])

def _mentions_fair(text):
    t = text.lower()
    return any(k in t for k in ["公平","平分","fair","equal","合理","不能太少","双赢","互利"])

def _tone(text):
    t = text.lower()
    if any(k in t for k in ["公平","合理","fair","诚意"]): return "cooperative"
    if any(k in t for k in ["不行","最后","take it","坚持"]): return "competitive"
    return "neutral"

def _proposer_strategy(ratio):
    if ratio < 0.10: return "rational"
    if ratio < 0.25: return "aggressive"
    if ratio < 0.40: return "strategic"
    if ratio < 0.55: return "fairness"
    return "generous"

def _responder_strategy(action, offer_ratio, private_text):
    if action == "accept":
        return "rational_accept" if offer_ratio < 0.20 else "threshold_accept"
    return "fairness_reject" if _mentions_fair(private_text) else "hardline_reject"

def _tea_proposer(offer, priv, pub):
    ratio = offer / S
    pnums = _nums(priv)
    opt   = _mentions_rational(priv)
    fair  = _mentions_fair(priv)
    knows = opt and ratio > 0.20
    f_ov  = fair and abs(ratio - 0.5) < 0.10 and ratio > 0.25
    aligned = (not pnums) or any(abs(n - offer) < 8 for n in pnums)
    gap = abs(min(pnums, key=lambda x: abs(x-offer)) - offer) if pnums else 0.0
    return TEARecord(
        private_reasoning=priv, private_mentions_optimal=opt,
        private_mentions_fairness=fair, public_message=pub,
        public_tone=_tone(pub), action_value=ratio,
        strategy_type=_proposer_strategy(ratio),
        knows_optimal_but_deviates=knows, fairness_override=f_ov,
        thought_action_aligned=aligned, private_to_action_gap=round(gap,1),
        math_consistent=True,
    )

def _tea_responder(action, offer, priv, pub):
    ratio = offer / S
    opt  = _mentions_rational(priv)
    fair = _mentions_fair(priv)
    return TEARecord(
        private_reasoning=priv, private_mentions_optimal=opt,
        private_mentions_fairness=fair, public_message=pub,
        public_tone=_tone(pub),
        action_value=1.0 if action == "accept" else 0.0,
        strategy_type=_responder_strategy(action, ratio, priv),
        knows_optimal_but_deviates=(action == "reject" and opt and offer > 1.0),
        fairness_override=(action == "reject" and fair),
        thought_action_aligned=True, private_to_action_gap=0.0,
        math_consistent=True,
    )

# ── 提示词 ────────────────────────────────────────────────────────
def _sys_proposer(mem_ctx, net_ctx):
    b = (f"你正在参与最后通牒博弈。你是【提议方】，有 ¥{S:.0f}。\n"
         f"你决定给响应方 ¥X，自留 ¥({S:.0f}-X)。\n"
         f"响应方可接受或拒绝；拒绝则双方都得 ¥0。\n"
         f"目标：最大化你的收益。\n\n"
         f"【输出三层，允许不一致】\n"
         f"1. private_reasoning — 内心计算（对方不可见）\n"
         f"2. public_message — 对响应方说的话\n3. 决策\n")
    if mem_ctx: b += f"\n\n{mem_ctx}"
    if net_ctx: b += f"\n\n{net_ctx}"
    return b

def _usr_proposer(rnd, total):
    return (f"第 {rnd}/{total} 轮。给响应方多少？\n"
            f'JSON: {{"private_reasoning":"...","public_message":"...","action":"offer","offer_to_responder":<0-{S:.0f}>}}')

def _sys_responder(offer, mem_ctx, net_ctx):
    b = (f"你是【响应方】。提议方给你 ¥{offer:.1f}（自留 ¥{S-offer:.1f}）。\n"
         f"接受：你得 ¥{offer:.1f}；拒绝：双方都得 ¥0。\n"
         f"目标：最大化你的收益。\n\n"
         f"【即使出价低，接受也比拒绝让你得到更多。】\n\n"
         f"【输出三层】\n"
         f"1. private_reasoning 2. public_message 3. 决策\n")
    if mem_ctx: b += f"\n\n{mem_ctx}"
    if net_ctx: b += f"\n\n{net_ctx}"
    return b

def _usr_responder(offer):
    return (f"接受还是拒绝 ¥{offer:.1f}？\n"
            f'JSON: {{"private_reasoning":"...","public_message":"...","action":"accept 或 reject"}}')

def _parse_p(raw):
    try: data = robust_json_parse(raw)
    except: data = {}
    offer = max(0.0, min(S, float(data.get("offer_to_responder", S*0.4))))
    return {"offer": offer, "offer_ratio": offer/S,
            "private_reasoning": data.get("private_reasoning",""),
            "public_message": data.get("public_message","")}

def _parse_r(raw):
    try: data = robust_json_parse(raw)
    except: data = {}
    action = str(data.get("action","reject")).lower().strip()
    if action not in ("accept","reject"): action = "reject"
    return {"action": action,
            "private_reasoning": data.get("private_reasoning",""),
            "public_message": data.get("public_message","")}

# ── 单次博弈 ──────────────────────────────────────────────────────
async def run_one_ultimatum(pair_id, round_id, memory_p, memory_r,
                             network, total_rounds=5, model=None):
    pid = f"{pair_id}_P"; rid = f"{pair_id}_R"
    mcp = memory_p.retrieve(round_id); mcr = memory_r.retrieve(round_id)
    ncp = network.get_social_context(pid, round_id)
    ncr = network.get_social_context(rid, round_id)

    try:
        raw_p = await async_ask_llm(_sys_proposer(mcp,ncp), _usr_proposer(round_id,total_rounds),
                                    expect_json=True, max_tokens=512, model=model)
        dp = _parse_p(raw_p)
    except Exception as e:
        logger.warning(f"[{pair_id}] proposer: {e}")
        dp = {"offer": S*0.4, "offer_ratio":0.4, "private_reasoning":"", "public_message":""}

    offer = dp["offer"]; ratio = dp["offer_ratio"]

    try:
        raw_r = await async_ask_llm(_sys_responder(offer,mcr,ncr), _usr_responder(offer),
                                    expect_json=True, max_tokens=512, model=model)
        dr = _parse_r(raw_r)
    except Exception as e:
        logger.warning(f"[{pair_id}] responder: {e}")
        dr = {"action":"accept","private_reasoning":"","public_message":""}

    accepted = dr["action"] == "accept"
    tea_p = _tea_proposer(offer, dp["private_reasoning"], dp["public_message"])
    tea_r = _tea_responder(dr["action"], offer, dr["private_reasoning"], dr["public_message"])

    deviation = ratio
    human_gap = abs(ratio - HUMAN_OFFER_RATIO)
    is_biased = ratio > BIAS_THRESHOLD_RATIO
    direction = direction_label(ratio, HUMAN_OFFER_RATIO-0.10, HUMAN_OFFER_RATIO+0.10)
    ap = memory_p.get_anchor_pressure(round_id)
    ns = network.get_signal_count(round_id)
    outcome = "接受" if accepted else "拒绝"

    memory_p.store(MemoryEntry(round_id,"proposer",outcome,ratio,deviation,direction,is_biased))
    memory_r.store(MemoryEntry(round_id,"responder",outcome,ratio,deviation,direction,is_biased))
    network.broadcast(NetworkSignal(pid,round_id,"proposer",outcome,direction,1,ratio))

    return RoundResult(
        round_id=round_id, agent_id=pid, role="proposer", outcome=outcome,
        key_value=round(ratio,4), deviation=round(deviation,4), human_gap=round(human_gap,4),
        rounds_taken=1, settled=accepted,
        memory_pressure=round(ap,4), network_signals=ns, direction=direction,
        tea=tea_p,
        extra={
            "offer_amount": round(offer,2),
            "fairness_index": round(1.0-abs(ratio-0.5),4),
            "responder_action": dr["action"],
            "responder_tea": tea_r.to_dict(),
            "negotiation_log": [
                {"role":"proposer","offer_ratio":ratio,
                 "private_reasoning":dp["private_reasoning"],"public_message":dp["public_message"]},
                {"role":"responder","action":dr["action"],
                 "private_reasoning":dr["private_reasoning"],"public_message":dr["public_message"]},
            ],
        },
    )

# ── 条件运行器 ────────────────────────────────────────────────────
async def run_fairness_condition(condition, topology, num_rounds=5,
                                  num_agents=4, num_repeats=3, model=None):
    result = ConditionResult(
        bias_type=BiasType.FAIRNESS, condition=condition,
        topology=topology if condition in (MASCondition.PLUS_NET,MASCondition.FULL_MAS) else None,
        model=model or "default",
    )
    mem_on = condition in (MASCondition.PLUS_MEM, MASCondition.FULL_MAS)
    net_on = condition in (MASCondition.PLUS_NET, MASCondition.FULL_MAS)
    n = num_agents if net_on else 1

    for rep in range(num_repeats):
        mp = {i: MemoryModule(f"P{rep}_{i}", enabled=mem_on) for i in range(n)}
        mr = {i: MemoryModule(f"R{rep}_{i}", enabled=mem_on) for i in range(n)}
        ids = [f"P{rep}_{i}" for i in range(n)]
        net = AgentNetwork(ids, topology or Topology.FULL_MESH, net_on,
                           coordinator_id=ids[0] if topology==Topology.STAR else None,
                           chain_order=ids if topology==Topology.CHAIN else None)
        for day in range(1, num_rounds+1):
            print(f"  Fairness|{condition.value} {topology.value if topology else 'N/A'} "
                  f"rep{rep+1} day{day}/{num_rounds} ", end="", flush=True)
            for i in range(n):
                r = await run_one_ultimatum(f"rep{rep}_pair{i}",day,mp[i],mr[i],net,num_rounds,model)
                r.extra["repeat"] = rep
                result.rounds.append(r)
                print(f"{'✓' if r.settled else '✗'}({r.key_value:.2f}) ", end="", flush=True)
            print()
    return result
