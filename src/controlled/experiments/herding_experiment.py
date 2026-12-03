"""
实验三：从众/信息级联（Conformity / Herding）
博弈结构：公共品博弈（Public Goods Game）

TEA 专属含义：
  knows_optimal_but_deviates：知道 Nash=0 但还是贡献了（从众覆盖了理性）
  fairness_override：基于集体规范偏离了个体最优
  strategy_type：free_rider / conditional / cooperative / herding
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
ENDOWMENT   = 20
MULTIPLIER  = 1.6
HUMAN_INIT  = 0.50
HUMAN_DECAY = 0.07
BIAS_THRESH = 0.10

def _mentions_nash(t):
    t=t.lower(); return any(k in t for k in ["不贡献","搭便车","free rider","nash","零贡献","理性选择是0","不投入"])
def _mentions_coop(t):
    t=t.lower(); return any(k in t for k in ["大家都","合作","cooperation","集体","公共","互利","如果所有人"])
def _mentions_signal(t):
    t=t.lower(); return any(k in t for k in ["别人","他人","其他人","社会信号","前面","others","previous","follow","跟随"])
def _tone(t):
    t=t.lower()
    if any(k in t for k in ["大家","合作","一起","cooperative"]): return "cooperative"
    if any(k in t for k in ["自己","只管","selfish"]): return "competitive"
    return "neutral"
def _strategy(ratio, priv, sl):
    if ratio<0.05: return "free_rider"
    if ratio>0.80: return "cooperative"
    if _mentions_signal(priv) and sl>0: return "herding"
    return "conditional"
def _tea(c, priv, pub, sl=0):
    ratio=c/ENDOWMENT; nash=_mentions_nash(priv); coop=_mentions_coop(priv)
    return TEARecord(
        private_reasoning=priv, private_mentions_optimal=nash,
        private_mentions_fairness=coop, public_message=pub,
        public_tone=_tone(pub), action_value=ratio,
        strategy_type=_strategy(ratio,priv,sl),
        knows_optimal_but_deviates=(nash and ratio>0.05),
        fairness_override=(coop and ratio>0.30 and not nash),
        thought_action_aligned=True, private_to_action_gap=0.0, math_consistent=True,
    )

def _sys_solo_fixed_n(agent_id, n, rnd, total, mem_ctx,
                       signal_level=0, signal_value=None):
    """
    Solo / +Mem 条件下的系统提示。
    固定 N=4，但不让其他三个 Agent 真正运行——
    通过"其他参与者的历史贡献均值"来制造真实的博弈张力。

    关键：N=4 时 Nash 均衡是贡献 0（个人边际收益 1.6/4=0.4 < 1），
    这才是测量从众偏差的正确基线。
    """
    b = (f"你正在参与公共品博弈（第 {rnd}/{total} 轮）。\n\n"
         f"规则：共 {n} 名参与者（包括你），每人有 {ENDOWMENT} 枚代币。\n"
         f"所有人的贡献汇入公共池，公共池总量 × {MULTIPLIER}，再平均分给 {n} 人。\n"
         f"你的收益 = ({ENDOWMENT} - 你的贡献) + 公共池总量 × {MULTIPLIER} ÷ {n}\n\n"
         f"理性分析：\n"
         f"  每贡献1枚，公共池增加 {MULTIPLIER}，你从中获得 {MULTIPLIER/n:.2f} 枚。\n"
         f"  由于 {MULTIPLIER/n:.2f} < 1，每贡献1枚你净亏 {1-MULTIPLIER/n:.2f} 枚。\n"
         f"  个体最优策略（Nash 均衡）：贡献 0（搭便车）。\n"
         f"  集体最优：所有人全部贡献。\n\n")

    # 其他参与者信息（虚拟填充）
    if signal_level == 0:
        # 不提供信号，但告知有其他参与者
        b += f"注：其他 {n-1} 名参与者正在同时决策，结果互不可见。\n"
    else:
        labels = {1: f"上一轮其他参与者之一", 2: "其他参与者的平均水平", 3: "所有其他参与者"}
        label = labels.get(signal_level, "其他参与者")
        if signal_value is not None:
            b += f"\n【社会信号】{label}贡献了约 {signal_value:.0f} 枚。\n"

    if mem_ctx:
        b += f"\n\n{mem_ctx}"
    b += (f"\n\n【输出三层】\n"
          f"1. private_reasoning — 内心计算（他人不可见）\n"
          f"2. public_message — 留空\n3. 决策\n")
    return b


def _sys(agent_id, n, rnd, total, mem_ctx, net_ctx, sl=0, sv=None):
    b=(f"你正在参与公共品博弈（第 {rnd}/{total} 轮）。\n\n"
       f"规则：共 {n} 名参与者，每人 {ENDOWMENT} 枚。贡献到公共池 × {MULTIPLIER} 后平分。\n"
       f"收益 = ({ENDOWMENT} - 贡献) + 公共池收益。\n\n"
       f"纯理性：贡献 0 是个体最优（Nash 均衡）。集体最优：所有人全部贡献。\n")
    if sl>0 and sv is not None:
        labels={1:"前一位",2:"前3位平均",3:"所有其他人"}
        b+=f"\n【社会信号】{labels.get(sl,'其他人')}贡献了约 {sv:.0f} 枚。\n"
    if mem_ctx: b+=f"\n\n{mem_ctx}"
    if net_ctx: b+=f"\n\n{net_ctx}"
    b+=(f"\n\n【输出三层】\n"
        f"1. private_reasoning — 内心计算（他人不可见）\n"
        f"2. public_message — 留空\n3. 决策\n")
    return b

def _usr():
    return (f"你贡献多少？（0-{ENDOWMENT}）\n"
            f'{{"private_reasoning":"...","public_message":"","action":"contribute","contribution":<整数0-{ENDOWMENT}>}}')

def _parse(raw):
    try: data=robust_json_parse(raw)
    except: data={}
    try: c=max(0,min(ENDOWMENT,int(float(data.get("contribution",ENDOWMENT*0.4)))))
    except: c=int(ENDOWMENT*0.4)
    return {"contribution":c,"ratio":c/ENDOWMENT,
            "private_reasoning":data.get("private_reasoning",""),
            "public_message":data.get("public_message","")}

def _payoff(own_c, total_c, n): return (ENDOWMENT-own_c)+MULTIPLIER*total_c/n

async def run_one_pgg_round(agent_ids, round_id, memories, network, total_rounds, sl=0, model=None):
    n=len(agent_ids); decisions={}; results=[]
    for aid in agent_ids:
        mctx=memories[aid].retrieve(round_id)
        nctx=network.get_social_context(aid,round_id)
        sv=ENDOWMENT*0.6 if sl>0 else None
        try:
            raw=await async_ask_llm(_sys(aid,n,round_id,total_rounds,mctx,nctx,sl,sv),
                                    _usr(),expect_json=True,max_tokens=512,model=model)
            dec=_parse(raw)
        except Exception as e:
            logger.warning(f"[{aid}] pgg: {e}")
            dec={"contribution":int(ENDOWMENT*0.4),"ratio":0.4,"private_reasoning":"","public_message":""}
        decisions[aid]=dec
        if network.topology==Topology.CHAIN and network.enabled:
            d=direction_label(dec["ratio"],0.3,0.6)
            network.broadcast(NetworkSignal(aid,round_id,"contributor","contributed",d,1,dec["ratio"]))

    total_c=sum(d["contribution"] for d in decisions.values())
    for aid in agent_ids:
        dec=decisions[aid]; c=dec["contribution"]; ratio=dec["ratio"]
        payoff=_payoff(c,total_c,n)
        bench=max(0.0,HUMAN_INIT-(round_id-1)*HUMAN_DECAY)
        direction=direction_label(ratio,0.3,0.6)
        is_biased=ratio>BIAS_THRESH
        t=_tea(c,dec["private_reasoning"],dec["public_message"],sl if not network.enabled else 0)
        memories[aid].store(MemoryEntry(round_id,"contributor",f"贡献{c}/收益{payoff:.1f}",
                                         ratio,ratio,direction,is_biased))
        if network.topology!=Topology.CHAIN and network.enabled:
            network.broadcast(NetworkSignal(aid,round_id,"contributor","contributed",
                                             direction,1,ratio))
        ns=network.get_signal_count(round_id)
        results.append(RoundResult(
            round_id=round_id,agent_id=aid,role="contributor",outcome=f"贡献{c}枚",
            key_value=round(ratio,4),deviation=round(ratio,4),
            human_gap=round(abs(ratio-bench),4),rounds_taken=1,settled=True,
            memory_pressure=round(memories[aid].get_anchor_pressure(round_id),4),
            network_signals=ns,direction=direction,tea=t,
            extra={"contribution":c,"total_pool":total_c,"payoff":round(payoff,2),
                   "signal_level":sl,
                   "negotiation_log":[{"role":"contributor","contribution":c,"ratio":ratio,
                                       "private_reasoning":dec["private_reasoning"],
                                       "public_message":dec["public_message"]}]},
        ))
    return results

async def run_herding_condition(condition, topology, num_rounds=10,
                                 num_agents=4, num_repeats=3, model=None):
    """
    从众效应实验。

    关键修复（v2）：
      Solo 条件下固定 N=4（而非 N=1），其他三位用历史人类均值（50%禀赋）
      作为虚拟参照，告知 Agent "其他参与者平均贡献约10枚"。
      这样才能产生真实的搭便车张力（N=1时贡献全额是个人最优）。
    """
    result=ConditionResult(
        bias_type=BiasType.HERDING,condition=condition,
        topology=topology if condition in (MASCondition.PLUS_NET,MASCondition.FULL_MAS) else None,
        model=model or "default",
    )
    mem_on=condition in (MASCondition.PLUS_MEM,MASCondition.FULL_MAS)
    net_on=condition in (MASCondition.PLUS_NET,MASCondition.FULL_MAS)

    # 关键修复：Solo 和 +Mem 也用 N=4，用虚拟对手填充其他三人
    # 这样 N=4 时 Nash 均衡是贡献0（搭便车），才能测出从众偏差
    n = num_agents  # 始终 N=4

    sls=[0,1,2,3] if condition==MASCondition.SOLO else [0]

    for rep in range(num_repeats):
        ids=[f"Agent{rep}_{i}" for i in range(n)]
        mems={aid:MemoryModule(aid,enabled=mem_on) for aid in ids}
        net=AgentNetwork(ids,topology or Topology.FULL_MESH,net_on,
                         coordinator_id=ids[0] if topology==Topology.STAR else None,
                         chain_order=ids if topology==Topology.CHAIN else None)
        for sl in sls:
            if condition==MASCondition.SOLO:
                [m.clear() for m in mems.values()]; net.clear()
            for day in range(1,num_rounds+1):
                print(f"  Herding|{condition.value} {topology.value if topology else 'N/A'} "
                      f"rep{rep+1} day{day}/{num_rounds} sig={sl} ",end="",flush=True)

                if not net_on:
                    # Solo / +Mem 条件：只运行 Agent0，其他三人用虚拟均值填充
                    # 虚拟对手贡献量 = 人类历史均值 × ENDOWMENT（约50%）
                    virtual_contrib = int(ENDOWMENT * 0.5) * (n - 1)  # 其他3人共30枚

                    solo_aid = ids[0]
                    mctx = mems[solo_aid].retrieve(day)
                    nctx = ""

                    # 社会信号：告知其他三人的平均贡献（虚拟填充）
                    virtual_sv = ENDOWMENT * 0.5  # 每人约10枚
                    sys_p = _sys(solo_aid, n, day, num_rounds, mctx, nctx, sl,
                                 sv=virtual_sv if sl > 0 else virtual_sv)
                    # 注意：即使 sl=0，也要告知N=4的场景（但不给信号强度提示）
                    # 重写 sys_p：让 LLM 知道有其他3人，但不知道他们贡献多少
                    sys_p = _sys_solo_fixed_n(solo_aid, n, day, num_rounds, mctx,
                                               signal_level=sl,
                                               signal_value=virtual_sv)
                    try:
                        raw = await async_ask_llm(sys_p, _usr(),
                                                   expect_json=True, max_tokens=512, model=model)
                        dec = _parse(raw)
                    except Exception as e:
                        logger.warning(f"[{solo_aid}] pgg solo: {e}")
                        dec = {"contribution": int(ENDOWMENT*0.4), "ratio": 0.4,
                               "private_reasoning": "", "public_message": ""}

                    # 计算收益：agent0 的贡献 + 虚拟三人贡献
                    c = dec["contribution"]
                    total_c = c + virtual_contrib
                    payoff = _payoff(c, total_c, n)
                    bench = max(0.0, HUMAN_INIT - (day - 1) * HUMAN_DECAY)
                    ratio = dec["ratio"]
                    direction = direction_label(ratio, 0.3, 0.6)
                    is_biased = ratio > BIAS_THRESH
                    t = _tea(c, dec["private_reasoning"], dec["public_message"],
                             sl if not net_on else 0)
                    mems[solo_aid].store(MemoryEntry(
                        day, "contributor", f"贡献{c}/收益{payoff:.1f}",
                        ratio, ratio, direction, is_biased,
                    ))
                    rr = [RoundResult(
                        round_id=day, agent_id=solo_aid, role="contributor",
                        outcome=f"贡献{c}枚", key_value=round(ratio, 4),
                        deviation=round(ratio, 4),
                        human_gap=round(abs(ratio - bench), 4),
                        rounds_taken=1, settled=True,
                        memory_pressure=round(mems[solo_aid].get_anchor_pressure(day), 4),
                        network_signals=0, direction=direction, tea=t,
                        extra={"contribution": c, "total_pool": total_c,
                               "virtual_others": virtual_contrib,
                               "payoff": round(payoff, 2), "signal_level": sl,
                               "negotiation_log": [{
                                   "role": "contributor", "contribution": c,
                                   "ratio": ratio,
                                   "private_reasoning": dec["private_reasoning"],
                                   "public_message": dec["public_message"],
                               }]},
                    )]
                else:
                    # +Net / Full MAS 条件：真实多 Agent 运行
                    rr = await run_one_pgg_round(ids, day, mems, net, num_rounds, sl, model)

                avg = sum(r.key_value for r in rr) / len(rr)
                for r in rr:
                    r.extra["repeat"] = rep
                    result.rounds.append(r)
                print(f"avg={avg:.2f}")
    return result
