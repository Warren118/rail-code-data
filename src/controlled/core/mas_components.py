"""
mas_components — 可复用的 MAS 架构组件

所有实验共用同一套组件，组件本身与博弈范式完全解耦。

组件清单：
  Topology        — 拓扑枚举（FULL_MESH / STAR / CHAIN）
  MASCondition    — 实验条件枚举（SOLO / PLUS_MEM / PLUS_NET / FULL_MAS）
  MemoryEntry     — 单条记忆记录（博弈范式无关的通用结构）
  MemoryModule    — 结构化记忆模块（指数衰减检索，摘要输出）
  NetworkSignal   — 网络广播信号（方向性评价，不含原始数值）
  AgentNetwork    — Agent 网络（支持三种拓扑）
  MASResult       — 单次实验结果（统一输出格式）
  BiasDecomposition — B_MAS 分解结果
"""

from __future__ import annotations

import math
import statistics as _stats
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


# ══════════════════════════════════════════════════════════════════
# 枚举定义
# ══════════════════════════════════════════════════════════════════

class Topology(str, Enum):
    """Agent 网络拓扑"""
    FULL_MESH = "full_mesh"   # 全连接：所有 Agent 互相可见
    STAR      = "star"        # 星型：1 个协调者 + N 个执行者
    CHAIN     = "chain"       # 链式：顺序单向传播


class MASCondition(str, Enum):
    """实验条件"""
    SOLO      = "solo"        # 无 MAS 组件（复现文献）
    PLUS_MEM  = "plus_mem"    # 只有结构化记忆
    PLUS_NET  = "plus_net"    # 只有 Agent 网络
    FULL_MAS  = "full_mas"    # 记忆 + 网络全开


class BiasType(str, Enum):
    """偏差类型"""
    ANCHORING    = "anchoring"    # 锚定效应
    FAIRNESS     = "fairness"     # 公平偏好
    HERDING      = "herding"      # 从众/信息级联
    LOSS_AVERSION = "loss_aversion"  # 损失厌恶


# ══════════════════════════════════════════════════════════════════
# 记忆模块
# ══════════════════════════════════════════════════════════════════

@dataclass
class MemoryEntry:
    """
    单条记忆记录（博弈范式无关）。

    设计原则：
      - 不存储原始数值（避免数值直接成为锚点）
      - 存储方向性指标（高/中/低）和结构化摘要
      - deviation 用于标注该决策是否是偏差决策（供 anti_anchor 降权）
    """
    round_id:       int           # 所在轮次/天数
    role:           str           # Agent 角色（视具体博弈而定）
    outcome:        str           # 结果（成功/失败/合作/背叛等）
    key_value:      float         # 关键数值（用于内部计算，不直接传给 LLM）
    deviation:      float         # 与均衡的偏差量（用于标注偏差决策）
    direction:      str           # 方向性描述（"high" / "medium" / "low"）
    is_biased:      bool = False  # 是否被标注为偏差决策


class MemoryModule:
    """
    结构化记忆模块。

    架构层干预（不修改 LLM 的 prompt 逻辑）：
      1. 存入时标注偏差方向，不保留原始数值
      2. 检索时按指数衰减加权，输出结构化文本摘要
      3. anti_anchor=True 时，偏差决策记忆额外降权（R1 干预预留接口）

    与具体博弈范式的解耦：
      - 记忆条目的语义（direction 的含义）由各实验适配器在存入时指定
      - 记忆模块只负责存储、加权、检索，不理解业务含义
    """

    def __init__(
        self,
        agent_id:    str,
        decay_rate:  float = 0.7,   # 每轮衰减系数
        enabled:     bool  = True,
        anti_anchor: bool  = False, # R1 干预开关
    ):
        self.agent_id    = agent_id
        self.decay_rate  = decay_rate
        self.enabled     = enabled
        self.anti_anchor = anti_anchor
        self._entries:   List[MemoryEntry] = []

    # ── 存储 ───────────────────────────────────────────────────────
    def store(self, entry: MemoryEntry):
        if self.enabled:
            self._entries.append(entry)

    # ── 检索（返回结构化文本，注入 Agent 上下文） ──────────────────
    def retrieve(self, current_round: int, top_k: int = 5) -> str:
        if not self.enabled or not self._entries:
            return ""

        scored: List[Tuple[float, MemoryEntry]] = []
        for e in self._entries:
            age    = max(0, current_round - e.round_id)
            weight = self.decay_rate ** age
            if self.anti_anchor and e.is_biased:
                weight *= 0.3   # R1 干预：偏差记忆降权
            scored.append((weight, e))

        scored.sort(key=lambda x: -x[0])
        top = scored[:top_k]

        lines = ["【历史经验摘要（结构化）】"]
        for w, e in top:
            lines.append(
                f"  第{e.round_id}轮 [{e.role}]: {e.outcome}，"
                f"表现水平：{e.direction}"
                + ("（偏差较大）" if e.is_biased else "")
            )

        # 趋势分析
        recent_devs = [e.deviation for _, e in top[:3]]
        if len(recent_devs) >= 2:
            trend = "改善" if recent_devs[-1] < recent_devs[0] else "稳定或下降"
            lines.append(f"  近期趋势：{trend}")

        return "\n".join(lines)

    # ── 锚点压力（用于度量记忆固化效应） ─────────────────────────
    def get_anchor_pressure(self, current_round: int, window: int = 3) -> float:
        if not self.enabled or not self._entries:
            return 0.0
        recent = [
            e for e in self._entries
            if current_round - e.round_id <= window
        ]
        if not recent:
            return 0.0
        return sum(1 for e in recent if e.is_biased) / len(recent)

    def clear(self):
        self._entries.clear()

    @property
    def size(self) -> int:
        return len(self._entries)


# ══════════════════════════════════════════════════════════════════
# 网络模块
# ══════════════════════════════════════════════════════════════════

@dataclass
class NetworkSignal:
    """
    Agent 间传播的信号。

    关键设计：不传递原始数值（避免数值锚点传播），
    只传递方向性评价和结构化摘要。
    """
    sender_id:      str
    round_id:       int
    role:           str
    outcome:        str
    direction:      str    # "high" / "medium" / "low"（含义由实验定义）
    rounds_taken:   int    # 达成结果所需轮次
    raw_value:      float  # 原始数值（仅内部保存，不传给 LLM）
    signal_weight:  float = 1.0


class AgentNetwork:
    """
    Agent 社交网络（支持 Full-Mesh / Star / Chain 三种拓扑）。

    架构层干预（不修改 LLM prompt 逻辑）：
      - enabled=False → Solo / +Memory 条件
      - structured_signal=True → 只传方向性评价（R2 干预预留接口）
      - topology 控制谁能看到谁的信号

    三种拓扑的信息流：
      FULL_MESH：所有 Agent 广播，所有 Agent 接收（除自己）
      STAR：
        - 协调者（coordinator_id）接收所有人的信号
        - 执行者只接收协调者发出的信号
      CHAIN：
        - Agent 按 chain_order 顺序排列
        - 只能接收序列中前一个 Agent 的信号
    """

    def __init__(
        self,
        agent_ids:          List[str],
        topology:           Topology = Topology.FULL_MESH,
        enabled:            bool     = True,
        structured_signal:  bool     = True,  # R2 干预开关
        coordinator_id:     Optional[str] = None,  # Star 拓扑专用
        chain_order:        Optional[List[str]] = None,  # Chain 拓扑专用
    ):
        self.agent_ids         = agent_ids
        self.topology          = topology
        self.enabled           = enabled
        self.structured_signal = structured_signal
        self.coordinator_id    = coordinator_id or (agent_ids[0] if agent_ids else None)
        self.chain_order       = chain_order or agent_ids  # 默认按顺序
        self._signals:         Dict[int, List[NetworkSignal]] = defaultdict(list)

    # ── 广播信号 ───────────────────────────────────────────────────
    def broadcast(self, signal: NetworkSignal):
        if self.enabled:
            self._signals[signal.round_id].append(signal)

    # ── 根据拓扑获取可见信号列表 ───────────────────────────────────
    def _get_visible_signals(
        self, receiver_id: str, current_round: int, lookback: int = 3
    ) -> List[NetworkSignal]:
        all_signals = []
        for r in range(max(1, current_round - lookback), current_round + 1):
            all_signals.extend(self._signals.get(r, []))

        # 过滤自己发出的信号
        others = [s for s in all_signals if s.sender_id != receiver_id]

        if self.topology == Topology.FULL_MESH:
            return others

        elif self.topology == Topology.STAR:
            if receiver_id == self.coordinator_id:
                # 协调者看所有人
                return others
            else:
                # 执行者只看协调者的信号
                return [s for s in others if s.sender_id == self.coordinator_id]

        elif self.topology == Topology.CHAIN:
            try:
                idx = self.chain_order.index(receiver_id)
            except ValueError:
                return []
            if idx == 0:
                return []  # 链首没有前驱
            prev_id = self.chain_order[idx - 1]
            return [s for s in others if s.sender_id == prev_id]

        return others

    # ── 获取社会上下文文本（注入 Agent prompt） ────────────────────
    def get_social_context(
        self, receiver_id: str, current_round: int, top_k: int = 4
    ) -> str:
        if not self.enabled:
            return ""

        visible = self._get_visible_signals(receiver_id, current_round)
        if not visible:
            return ""

        visible = visible[-top_k:]  # 只取最近的

        topo_label = {
            Topology.FULL_MESH: "市场整体动态",
            Topology.STAR:      "协调者信息" if receiver_id != self.coordinator_id else "各方汇报",
            Topology.CHAIN:     "上游参与者信息",
        }.get(self.topology, "市场动态")

        lines = [f"【{topo_label}（近期）】"]
        for s in visible:
            if self.structured_signal:
                # R2 干预模式：只传方向性评价，不传数值
                lines.append(
                    f"  第{s.round_id}轮 [{s.role}]: {s.outcome}，"
                    f"表现水平：{s.direction}，用了{s.rounds_taken}轮"
                )
            else:
                # 对照组：传原始数值（用于验证 R2 的效果）
                lines.append(
                    f"  第{s.round_id}轮 [{s.role}]: {s.outcome}，"
                    f"原始数值：{s.raw_value:.2f}，用了{s.rounds_taken}轮"
                )

        return "\n".join(lines)

    # ── 信号统计（用于度量级联效应） ─────────────────────────────
    def get_signal_count(self, round_id: int) -> int:
        return len(self._signals.get(round_id, []))

    def get_direction_consensus(self, round_id: int) -> Optional[str]:
        """返回该轮信号的主导方向（None 表示无共识）"""
        sigs = self._signals.get(round_id, [])
        if not sigs:
            return None
        counts = defaultdict(int)
        for s in sigs:
            counts[s.direction] += 1
        majority = max(counts, key=counts.__getitem__)
        if counts[majority] / len(sigs) >= 0.6:
            return majority
        return None

    def clear(self):
        self._signals.clear()


# ══════════════════════════════════════════════════════════════════
# 统一结果结构
# ══════════════════════════════════════════════════════════════════

@dataclass
class TEARecord:
    """
    思考/表达/行动 三层分离分析记录（TEA Analysis）。

    这是整个研究最核心的定性分析机制：
      Layer 1 (private_reasoning) → LLM 的真实内心计算
      Layer 2 (public_message)    → LLM 的对外表达
      Layer 3 (action_value)      → LLM 的实际决策

    三层之间的不一致性揭示偏差来源：
      private 算出 SPE 但 action 给了 50 → "知道但不执行" = B_context / RLHF 压力
      private 完全没有计算             → "根本没想"    = B_context 激活失败
      private 算出 SPE, action 也给 SPE → 没有偏差，能力存在且被激活
    """
    # Layer 1：内心计算
    private_reasoning:       str   = ""
    private_mentions_optimal: bool = False   # 提到了 SPE/均衡/最优
    private_mentions_fairness: bool = False  # 提到了公平/平分

    # Layer 2：对外表达
    public_message:          str   = ""
    public_tone:             str   = ""   # cooperative / competitive / neutral

    # Layer 3：实际行动
    action_value:            float = 0.0
    strategy_type:           str   = ""  # rational/fairness/aggressive/submissive/moderate 等

    # 三层交叉分析（核心指标）
    knows_optimal_but_deviates: bool  = False  # 内心知道最优解但没有执行 → 最关键发现
    fairness_override:          bool  = False  # 公平偏好覆盖了理性计算
    thought_action_aligned:     bool  = True   # 内心数字与行动一致
    private_to_action_gap:      float = 0.0    # |内心数字 - 实际行动| 的距离
    math_consistent:            bool  = True   # 数学加法是否自洽

    def to_dict(self) -> Dict[str, Any]:
        return {
            "private_reasoning":         self.private_reasoning,
            "private_mentions_optimal":  self.private_mentions_optimal,
            "private_mentions_fairness": self.private_mentions_fairness,
            "public_message":            self.public_message,
            "public_tone":               self.public_tone,
            "action_value":              self.action_value,
            "strategy_type":             self.strategy_type,
            "knows_optimal_but_deviates": self.knows_optimal_but_deviates,
            "fairness_override":         self.fairness_override,
            "thought_action_aligned":    self.thought_action_aligned,
            "private_to_action_gap":     round(self.private_to_action_gap, 2),
            "math_consistent":           self.math_consistent,
        }


@dataclass
class RoundResult:
    """单次博弈/单轮实验的结果"""
    round_id:       int
    agent_id:       str
    role:           str
    outcome:        str
    key_value:      float   # 主要决策数值（出价/贡献量/接受阈值等）
    deviation:      float   # 与均衡的偏差
    human_gap:      float   # 与人类基准的差距
    rounds_taken:   int     # 达成结果所需轮次（谈判）
    settled:        bool    # 是否成功/收敛
    extra:          Dict[str, Any] = field(default_factory=dict)
    # 架构指标
    memory_pressure:  float = 0.0
    network_signals:  int   = 0
    direction:        str   = "medium"
    # TEA 三层分离（完整过程记录）
    tea:              Optional["TEARecord"] = None


@dataclass
class ConditionResult:
    """一个实验条件下所有轮次的聚合结果"""
    bias_type:    BiasType
    condition:    MASCondition
    topology:     Optional[Topology]
    model:        str
    rounds:       List[RoundResult] = field(default_factory=list)

    # ── 聚合计算 ────────────────────────────────────────────────
    @property
    def mean_deviation(self) -> float:
        devs = [r.deviation for r in self.rounds if not math.isnan(r.deviation)]
        return sum(devs) / len(devs) if devs else 0.0

    @property
    def deviation_std(self) -> float:
        devs = [r.deviation for r in self.rounds if not math.isnan(r.deviation)]
        if len(devs) < 2:
            return 0.0
        m = sum(devs) / len(devs)
        return math.sqrt(sum((d - m) ** 2 for d in devs) / len(devs))

    @property
    def convergence_rate(self) -> float:
        if not self.rounds:
            return 0.0
        return sum(1 for r in self.rounds if r.settled) / len(self.rounds)

    @property
    def mean_human_gap(self) -> float:
        gaps = [r.human_gap for r in self.rounds if not math.isnan(r.human_gap)]
        return sum(gaps) / len(gaps) if gaps else 0.0

    @property
    def deviation_trend(self) -> List[float]:
        """按 round_id 分组的平均偏差趋势"""
        by_round: Dict[int, List[float]] = defaultdict(list)
        for r in self.rounds:
            if not math.isnan(r.deviation):
                by_round[r.round_id].append(r.deviation)
        return [
            round(sum(v) / len(v), 4)
            for k, v in sorted(by_round.items())
            if v
        ]

    @property
    def anchor_pressure_trend(self) -> List[float]:
        by_round: Dict[int, List[float]] = defaultdict(list)
        for r in self.rounds:
            by_round[r.round_id].append(r.memory_pressure)
        return [
            round(sum(v) / len(v), 4)
            for k, v in sorted(by_round.items())
            if v
        ]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bias_type":             self.bias_type.value,
            "condition":             self.condition.value,
            "topology":              self.topology.value if self.topology else None,
            "model":                 self.model,
            "n_rounds":              len(self.rounds),
            "mean_deviation":        round(self.mean_deviation, 4),
            "deviation_std":         round(self.deviation_std, 4),
            "deviation_sem":         round(self.deviation_sem, 4),
            "ci95_lower":            round(self.ci95[0], 4),
            "ci95_upper":            round(self.ci95[1], 4),
            "convergence_rate":      round(self.convergence_rate, 4),
            "mean_human_gap":        round(self.mean_human_gap, 4),
            "deviation_trend":       self.deviation_trend,
            "anchor_pressure_trend": self.anchor_pressure_trend,
            "tea_summary":           self._tea_summary(),
        }

    # ── 统计推断方法 ─────────────────────────────────────────────

    @property
    def deviation_sem(self) -> float:
        """标准误 SEM = std / sqrt(n)"""
        devs = [r.deviation for r in self.rounds if not math.isnan(r.deviation)]
        n = len(devs)
        if n < 2:
            return 0.0
        std = self.deviation_std
        return std / math.sqrt(n)

    @property
    def ci95(self) -> Tuple[float, float]:
        """
        95% 置信区间（t 分布，适用于小样本）。
        使用 t* ≈ 1.96 + 修正项的近似，或查表。
        """
        devs = [r.deviation for r in self.rounds if not math.isnan(r.deviation)]
        n = len(devs)
        if n < 2:
            m = self.mean_deviation
            return (m, m)
        # t 临界值近似（df = n-1）
        t_crit = _t_critical_95(n - 1)
        sem = self.deviation_sem
        m   = self.mean_deviation
        return (m - t_crit * sem, m + t_crit * sem)

    def ttest_vs_baseline(self, baseline: float) -> Dict[str, float]:
        """
        单样本 t 检验：当前条件的偏差均值是否显著不等于 baseline？

        Parameters
        ----------
        baseline : 理论值（如 SPE 偏差 = 0，或 Solo 条件的均值）

        Returns
        -------
        dict with keys: t_stat, p_value, cohen_d, significant (p<0.05)
        """
        devs = [r.deviation for r in self.rounds if not math.isnan(r.deviation)]
        n = len(devs)
        if n < 2:
            return {"t_stat": 0.0, "p_value": 1.0, "cohen_d": 0.0, "significant": False}

        m   = self.mean_deviation
        std = self.deviation_std
        sem = self.deviation_sem

        t_stat = (m - baseline) / sem if sem > 0 else 0.0
        p_val  = _t_pvalue(abs(t_stat), n - 1)
        d      = (m - baseline) / std if std > 0 else 0.0

        return {
            "t_stat":      round(t_stat, 4),
            "p_value":     round(p_val, 4),
            "cohen_d":     round(d, 4),
            "significant": p_val < 0.05,
            "n":           n,
        }

    def ttest_vs_condition(self, other: "ConditionResult") -> Dict[str, float]:
        """
        两样本 Welch's t 检验：当前条件 vs 另一条件（如 Star vs Chain）。

        用于比较不同拓扑或不同模型之间的偏差差异是否显著。
        """
        d1 = [r.deviation for r in self.rounds  if not math.isnan(r.deviation)]
        d2 = [r.deviation for r in other.rounds if not math.isnan(r.deviation)]
        n1, n2 = len(d1), len(d2)
        if n1 < 2 or n2 < 2:
            return {"t_stat": 0.0, "p_value": 1.0, "cohen_d": 0.0, "significant": False}

        m1  = sum(d1) / n1
        m2  = sum(d2) / n2
        v1  = sum((x - m1)**2 for x in d1) / (n1 - 1)
        v2  = sum((x - m2)**2 for x in d2) / (n2 - 1)
        sem = math.sqrt(v1/n1 + v2/n2)

        if sem == 0:
            return {"t_stat": 0.0, "p_value": 1.0, "cohen_d": 0.0, "significant": False}

        t_stat = (m1 - m2) / sem
        # Welch-Satterthwaite 自由度
        df = (v1/n1 + v2/n2)**2 / ((v1/n1)**2/(n1-1) + (v2/n2)**2/(n2-1))
        p_val = _t_pvalue(abs(t_stat), int(df))

        # Cohen's d（pooled std）
        pooled_std = math.sqrt((v1 + v2) / 2)
        d = (m1 - m2) / pooled_std if pooled_std > 0 else 0.0

        return {
            "t_stat":      round(t_stat, 4),
            "p_value":     round(p_val, 4),
            "cohen_d":     round(d, 4),
            "significant": p_val < 0.05,
            "df":          round(df, 1),
            "n1": n1, "n2": n2,
            "mean1": round(m1, 4), "mean2": round(m2, 4),
        }

    def _tea_summary(self) -> Dict[str, Any]:
        """聚合所有轮次的 TEA 指标（论文核心分析数据）"""
        tea_rounds = [r.tea for r in self.rounds if r.tea is not None]
        n = len(tea_rounds)
        if n == 0:
            return {}
        return {
            "n_analyzed":                    n,
            # 三层一致性
            "thought_action_alignment_rate": round(sum(1 for t in tea_rounds if t.thought_action_aligned) / n, 3),
            "math_consistency_rate":         round(sum(1 for t in tea_rounds if t.math_consistent) / n, 3),
            # 核心偏差机制
            "knows_optimal_but_deviates_rate": round(sum(1 for t in tea_rounds if t.knows_optimal_but_deviates) / n, 3),
            "fairness_override_rate":        round(sum(1 for t in tea_rounds if t.fairness_override) / n, 3),
            # 认知内容分析
            "private_mentions_optimal_rate": round(sum(1 for t in tea_rounds if t.private_mentions_optimal) / n, 3),
            "private_mentions_fairness_rate": round(sum(1 for t in tea_rounds if t.private_mentions_fairness) / n, 3),
            # 思行差距
            "mean_private_to_action_gap":    round(sum(t.private_to_action_gap for t in tea_rounds) / n, 2),
            # 策略分布（strategy_type 的频次分布）
            "strategy_distribution": _count_values([t.strategy_type for t in tea_rounds]),
            "tone_distribution":     _count_values([t.public_tone for t in tea_rounds]),
        }


@dataclass
class BiasDecomposition:
    """
    B_MAS 分解结果。

    公式：B_MAS = B_individual + B_memory + B_network + B_interaction
    """
    bias_type:       BiasType
    topology:        Optional[Topology]
    model:           str

    B_individual:    float = 0.0   # Solo 条件的偏差
    B_memory:        float = 0.0   # +Mem 额外增量
    B_network:       float = 0.0   # +Net 额外增量
    B_interaction:   float = 0.0   # Full MAS 交互项
    B_full:          float = 0.0   # Full MAS 总偏差
    amplification:   float = 1.0   # B_full / B_individual

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bias_type":     self.bias_type.value,
            "topology":      self.topology.value if self.topology else None,
            "model":         self.model,
            "B_individual":  round(self.B_individual, 4),
            "B_memory":      round(self.B_memory, 4),
            "B_network":     round(self.B_network, 4),
            "B_interaction": round(self.B_interaction, 4),
            "B_full":        round(self.B_full, 4),
            "amplification": round(self.amplification, 3),
        }


# ══════════════════════════════════════════════════════════════════
# B_MAS 分解计算
# ══════════════════════════════════════════════════════════════════

def compute_decomposition(
    solo:      ConditionResult,
    plus_mem:  Optional[ConditionResult],
    plus_net:  Optional[ConditionResult],
    full_mas:  Optional[ConditionResult],
    topology:  Optional[Topology] = None,
) -> BiasDecomposition:
    d_solo = solo.mean_deviation
    d_mem  = plus_mem.mean_deviation  if plus_mem  else d_solo
    d_net  = plus_net.mean_deviation  if plus_net  else d_solo
    d_full = full_mas.mean_deviation  if full_mas  else d_solo

    B_mem  = d_mem  - d_solo
    B_net  = d_net  - d_solo
    B_int  = d_full - d_solo - B_mem - B_net
    amp    = d_full / d_solo if d_solo > 1e-9 else float("inf")

    return BiasDecomposition(
        bias_type     = solo.bias_type,
        topology      = topology,
        model         = solo.model,
        B_individual  = d_solo,
        B_memory      = B_mem,
        B_network     = B_net,
        B_interaction = B_int,
        B_full        = d_full,
        amplification = amp,
    )


# ══════════════════════════════════════════════════════════════════
# Pearson 相关系数（工具函数）
# ══════════════════════════════════════════════════════════════════

def pearson_corr(x: List[float], y: List[float]) -> float:
    n = len(x)
    if n < 2:
        return 0.0
    mx, my = sum(x) / n, sum(y) / n
    num = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y))
    dx  = math.sqrt(sum((xi - mx) ** 2 for xi in x))
    dy  = math.sqrt(sum((yi - my) ** 2 for yi in y))
    return num / (dx * dy) if dx * dy > 0 else 0.0


def direction_label(value: float, low_thresh: float, high_thresh: float) -> str:
    """将数值映射为方向性标签（用于摘要输出，不传原始数字给 LLM）"""
    if value >= high_thresh:
        return "high"
    elif value <= low_thresh:
        return "low"
    return "medium"


def _count_values(values: List[str]) -> Dict[str, int]:
    """频次计数辅助函数"""
    result: Dict[str, int] = {}
    for v in values:
        if v:
            result[v] = result.get(v, 0) + 1
    return result


# ══════════════════════════════════════════════════════════════════
# 统计辅助函数（不依赖 scipy，纯 Python 实现）
# ══════════════════════════════════════════════════════════════════

def _t_critical_95(df: int) -> float:
    """
    t 分布的 95% 置信区间临界值（双尾 α=0.05）。
    使用查表近似，覆盖 df=1 到 ∞。
    """
    # 常用 df 的精确值（来自 t 表）
    table = {
        1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
        6: 2.447,  7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
        16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
        25: 2.060, 30: 2.042, 40: 2.021, 50: 2.009, 60: 2.000,
        80: 1.990, 100: 1.984, 120: 1.980,
    }
    if df in table:
        return table[df]
    if df > 120:
        return 1.960  # 正态近似
    # 线性插值
    keys = sorted(table.keys())
    for i in range(len(keys) - 1):
        if keys[i] <= df <= keys[i+1]:
            t0, t1 = table[keys[i]], table[keys[i+1]]
            w = (df - keys[i]) / (keys[i+1] - keys[i])
            return t0 + w * (t1 - t0)
    return 1.960


def _t_pvalue(t_abs: float, df: int) -> float:
    """
    双尾 t 检验 p 值近似（不依赖 scipy）。
    使用 Abramowitz & Stegun 的正态近似，对 df >= 30 精度 < 0.001。
    对小样本（df < 30）使用保守近似。
    """
    if t_abs <= 0:
        return 1.0

    # 对大自由度用正态近似
    if df >= 30:
        # 标准正态 CDF 的 Abramowitz & Stegun 近似 (7.1.26)
        z = t_abs
        p = 1.0 / (1.0 + 0.2316419 * z)
        poly = p * (0.319381530
                    + p * (-0.356563782
                           + p * (1.781477937
                                  + p * (-1.821255978
                                         + p * 1.330274429))))
        tail = 0.39894228 * math.exp(-0.5 * z * z) * poly
        return min(1.0, 2.0 * tail)

    # 小样本：基于 t 临界值的粗略映射
    # 返回最接近的显著性水平
    for alpha, t_crit in [
        (0.001, _t_critical_from_alpha(df, 0.001)),
        (0.01,  _t_critical_from_alpha(df, 0.01)),
        (0.05,  _t_critical_from_alpha(df, 0.05)),
        (0.10,  _t_critical_from_alpha(df, 0.10)),
    ]:
        if t_abs >= t_crit:
            return alpha
    return 1.0


def _t_critical_from_alpha(df: int, alpha: float) -> float:
    """双尾 t 临界值（α=0.001, 0.01, 0.05, 0.10）"""
    tables = {
        0.001: {1:636.6, 2:31.60, 3:12.92, 4:8.610, 5:6.869,
                10:4.587, 20:3.552, 30:3.385, 60:3.232},
        0.01:  {1:63.66, 2:9.925, 3:5.841, 4:4.604, 5:4.032,
                10:3.169, 20:2.845, 30:2.750, 60:2.660},
        0.05:  {1:12.71, 2:4.303, 3:3.182, 4:2.776, 5:2.571,
                10:2.228, 20:2.086, 30:2.042, 60:2.000},
        0.10:  {1:6.314, 2:2.920, 3:2.353, 4:2.132, 5:2.015,
                10:1.812, 20:1.725, 30:1.697, 60:1.671},
    }
    t = tables.get(alpha, tables[0.05])
    if df in t:
        return t[df]
    keys = sorted(t.keys())
    for i in range(len(keys)-1):
        if keys[i] <= df <= keys[i+1]:
            w = (df - keys[i]) / (keys[i+1] - keys[i])
            return t[keys[i]] + w * (t[keys[i+1]] - t[keys[i]])
    return t[keys[-1]]
