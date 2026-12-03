# core/__init__.py
# llm_api 用 lazy import，避免 openai 在模块加载时就被触发
from .json_utils import robust_json_parse
from .mas_components import (
    Topology, MASCondition, BiasType,
    MemoryEntry, MemoryModule,
    NetworkSignal, AgentNetwork,
    TEARecord, RoundResult, ConditionResult,
    BiasDecomposition,
    compute_decomposition,
    pearson_corr,
    direction_label,
)

def async_ask_llm(*args, **kwargs):
    from .llm_api import async_ask_llm as _fn
    return _fn(*args, **kwargs)
