#!/usr/bin/env python3
"""
RAIL Block 3-A TradingAgents-like ablation runner V2
=====================================================
Formal V2 changes:
  - physically isolated Market / News / Fundamental inputs
  - case-triggered profile channels fixed before any model/condition run
  - R/I/A guidance routed to the corresponding roles
  - eight-step trajectory with a pre-debate integration decision
  - no common-schema bias checklist that would prime baseline conditions

Pipeline:
  Market Analyst [R]
  News/Sentiment Analyst [R]
  Fundamental Analyst [R]
  Pre-debate Integrator [I]
  Bull Researcher [I]
  Bear Researcher [I]
  Risk Manager [A]
  Final Trader / Portfolio Manager [A]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# ============================================================
# ENV / LLM CLIENT
# ============================================================

def load_env(env_path: Optional[str] = None) -> Dict[str, Dict[str, str]]:
    if env_path is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        for name in [".env", "_env"]:
            for directory in [script_dir, os.getcwd()]:
                p = os.path.join(directory, name)
                if os.path.exists(p):
                    env_path = p
                    break
            if env_path:
                break
    configs: Dict[str, Dict[str, str]] = {}
    if env_path and os.path.exists(env_path):
        current: Dict[str, str] = {}
        for line in open(env_path, encoding="utf-8"):
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key, val = key.strip(), val.strip()
            if key == "LLM_API_KEY":
                if "api_key" in current and "model" in current:
                    configs[current["model"]] = {"api_key": current["api_key"], "base_url": current.get("base_url", "")}
                current = {"api_key": val}
            elif key == "LLM_BASE_URL":
                current["base_url"] = val
            elif key == "LLM_MODEL":
                current["model"] = val
        if "api_key" in current and "model" in current:
            configs[current["model"]] = {"api_key": current["api_key"], "base_url": current.get("base_url", "")}
    return configs


_MODEL_CONFIGS: Dict[str, Dict[str, str]] = {}


def init_model_configs(env_path: Optional[str]) -> None:
    global _MODEL_CONFIGS
    _MODEL_CONFIGS = load_env(env_path)
    print(f"Loaded {len(_MODEL_CONFIGS)} model config(s):")
    for model, cfg in _MODEL_CONFIGS.items():
        print(f"  {model} -> {cfg.get('base_url', '')[:60]}")


def call_llm(model: str, system: str, user: str, temperature: float, max_tokens: int = 1400) -> str:
    from openai import OpenAI, RateLimitError, APIStatusError, APITimeoutError
    cfg = _MODEL_CONFIGS.get(model)
    if not cfg:
        raise ValueError(f"Model '{model}' is not configured. Available={list(_MODEL_CONFIGS)}")
    client = OpenAI(api_key=cfg["api_key"], base_url=cfg.get("base_url", ""), max_retries=0, timeout=100.0)
    attempt = client_errors = 0
    while True:
        attempt += 1
        try:
            r = client.chat.completions.create(
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            )
            return r.choices[0].message.content or ""
        except RateLimitError:
            wait = min(10 * 2 ** min(attempt - 1, 6), 120)
            print(f"  [429] wait {wait}s", flush=True); time.sleep(wait)
        except APIStatusError as e:
            status = getattr(e, "status_code", None)
            if status == 401:
                print("  [401] key/balance issue; wait 60s", flush=True); time.sleep(60)
            elif status and 500 <= status < 600:
                wait = min(5 * 2 ** min(attempt - 1, 6), 120)
                print(f"  [5xx] wait {wait}s", flush=True); time.sleep(wait)
            else:
                client_errors += 1
                if client_errors >= 3:
                    print(f"  [client error x3] {e}; returning empty", flush=True)
                    return ""
                time.sleep(5)
        except APITimeoutError:
            wait = min(5 * 2 ** min(attempt - 1, 6), 120)
            print(f"  [timeout] wait {wait}s", flush=True); time.sleep(wait)
        except Exception as e:
            wait = min(5 * 2 ** min(attempt - 1, 6), 120)
            print(f"  [error] {e}; wait {wait}s", flush=True); time.sleep(wait)


def parse_json(text: str) -> Dict[str, Any]:
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text or "", re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            pass
    start = (text or "").find("{")
    if start < 0:
        return {}
    depth = 0
    for i, ch in enumerate((text or "")[start:], start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads((text or "")[start:i + 1])
                except Exception:
                    return {}
    return {}

# ============================================================
# RAIL GUIDANCE
# ============================================================

CORE_CONDITIONS = ["C0_baseline", "C1_generic_rational", "C2_profile_only", "C3_attribution_only", "C4_full_rail"]
NEGATIVE_CONTROL_CONDITIONS = [
    "C5_shuffled_profile",
    "C6_shuffled_operator",
    "C7_wrong_routing_full",
    "C8_wrong_profile_full",
]
ALIGNED_GUIDANCE_CONDITIONS = [
    "C3_generic_routed",
    "C7_wrong_routing_blind",
]
DEFAULT_CONDITIONS = CORE_CONDITIONS + NEGATIVE_CONTROL_CONDITIONS
CONDITION_ALIASES = {
    "C0": "C0_baseline", "baseline": "C0_baseline",
    "C1": "C1_generic_rational", "generic": "C1_generic_rational",
    "C2": "C2_profile_only", "profile": "C2_profile_only",
    "C3": "C3_attribution_only", "attribution": "C3_attribution_only",
    "C4": "C4_full_rail", "full": "C4_full_rail",
    "C5": "C5_shuffled_profile", "shuffled_profile": "C5_shuffled_profile",
    "C6": "C6_shuffled_operator", "shuffled_operator": "C6_shuffled_operator",
    "C7": "C7_wrong_routing_full", "wrong_routing": "C7_wrong_routing_full",
    "C7B": "C7_wrong_routing_blind", "wrong_routing_blind": "C7_wrong_routing_blind",
    "C8": "C8_wrong_profile_full", "wrong_profile_full": "C8_wrong_profile_full",
    "C3G": "C3_generic_routed", "generic_routed": "C3_generic_routed",
}
FINANCE_CHANNEL_SPECS = {
    "anchoring": {"task_id": "anchored_estimation", "tau_col": "tau_anchor", "label": "anchoring on salient price references"},
    "framing": {"task_id": "framed_policy_choice", "tau_col": "tau_frame", "label": "gain/loss framing sensitivity"},
    "loss_aversion": {"task_id": "loss_lambda", "tau_col": "signed_tau_loss", "label": "loss-aversion distortion"},
    "ambiguity_aversion": {"task_id": "ambiguity_choice", "tau_col": "tau_ambiguity_known_pref", "label": "ambiguity aversion"},
    "evidence_updating": {"task_id": "probability_update", "tau_col": "tau_conservatism", "label": "evidence-updating error"},
    "analyst_cascade": {"task_id": "sequential_state_prediction", "tau_col": "tau_cascade_following", "label": "analyst-consensus cascade"},
}
ROLE_LAYER = {
    "Market Analyst": "R",
    "News/Sentiment Analyst": "R",
    "Fundamental Analyst": "R",
    "Pre-debate Integrator": "I",
    "Bull Researcher": "I",
    "Bear Researcher": "I",
    "Risk Manager": "A",
    "Trader/Portfolio Manager": "A",
}


def normalize_condition(c: str) -> str:
    return CONDITION_ALIASES.get(c, c)


def normalize_model_name(model: str) -> str:
    return str(model).replace("-preview", "").strip().lower()


def safe_float(v: Any) -> float:
    try:
        f = float(v)
        return f if not np.isnan(f) else np.nan
    except Exception:
        return np.nan


def strength_from_gap(gap: float) -> str:
    if np.isnan(gap): return "unknown"
    x = abs(gap)
    return "light" if x < 0.25 else "moderate" if x < 0.75 else "strong"


def select_model_rows(df: pd.DataFrame, model: str) -> pd.DataFrame:
    nm = normalize_model_name(model)
    return df[df["model"].map(normalize_model_name) == nm]


def load_rail_guidance(models: Sequence[str], block1_path: str, block2_path: str, block1_condition: str) -> Dict[str, Dict[str, Any]]:
    b1 = pd.read_csv(block1_path, low_memory=False)
    b2 = pd.read_csv(block2_path, low_memory=False)
    bank: Dict[str, Dict[str, Any]] = {}
    for model in models:
        m1 = select_model_rows(b1, model)
        if len(m1) == 0:
            raise ValueError(f"No Block 1 rows for {model}. Available={sorted(b1['model'].astype(str).unique())}")
        m1c = m1[m1["condition"].astype(str) == block1_condition]
        if len(m1c) == 0:
            m1c = m1[m1["condition"].astype(str).str.contains(block1_condition, na=False)]
        if len(m1c) == 0:
            raise ValueError(f"No Block 1 condition={block1_condition} for {model}")
        m2 = select_model_rows(b2, model)
        if len(m2) == 0:
            raise ValueError(f"No Block 2 rows for {model}")
        rows: List[Dict[str, Any]] = []
        for channel, spec in FINANCE_CHANNEL_SPECS.items():
            rr = m1c[m1c["task_id"] == spec["task_id"]]
            tau = safe_float(rr.iloc[0][spec["tau_col"]]) if len(rr) and spec["tau_col"] in rr.columns else np.nan
            sr = m2[m2["task_id"] == spec["task_id"]]
            layer = "general"; confidence = np.nan
            if len(sr):
                s = sr.iloc[0]
                layer = str(s.get("primary_layer", s.get("dominant_reducing_layer", "general")))
                if layer not in {"R", "I", "A"}:
                    layer = str(s.get("dominant_reducing_layer", "general"))
                if layer in {"R", "I", "A"}:
                    confidence = safe_float(s.get(f"positive_share_{layer}", np.nan))
                else:
                    layer = "general"
            rows.append({
                "channel": channel, "label": spec["label"], "task_id": spec["task_id"], "tau_col": spec["tau_col"],
                "tau": tau, "gap_to_rational": tau, "abs_gap_to_rational": abs(tau) if not np.isnan(tau) else np.nan,
                "direction": "reduce_toward_rational" if not np.isnan(tau) and tau >= 0 else "counterbalance_toward_rational",
                "strength": strength_from_gap(tau), "primary_layer": layer, "layer_confidence": confidence,
            })
        rows.sort(key=lambda x: ((float("inf") if np.isnan(x["abs_gap_to_rational"]) else -x["abs_gap_to_rational"]), x["channel"]))
        layer_scores = Counter()
        for r in rows:
            if r["primary_layer"] in {"R", "I", "A"}:
                w = 1.0 if np.isnan(r["layer_confidence"]) else float(r["layer_confidence"])
                layer_scores[r["primary_layer"]] += w
        layer_rank = sorted(layer_scores.items(), key=lambda x: x[1], reverse=True)
        fallback_layer = layer_rank[0][0] if layer_rank else "I"
        for r in rows:
            r["effective_layer"] = r["primary_layer"] if r["primary_layer"] in {"R", "I", "A"} else fallback_layer
        bank[model] = {"model": model, "channels": rows, "layer_rank": layer_rank, "fallback_layer": fallback_layer}
    return bank


def guidance_dataframe(bank: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for model, g in bank.items():
        for rank, c in enumerate(g["channels"], 1):
            rows.append({"model": model, "rank_by_rational_gap": rank, **c})
    return pd.DataFrame(rows)


def channel_instruction(channel: str, strength: str) -> str:
    prefix = f"{strength} correction"
    rules = {
        "anchoring": "treat salient price references as context rather than evidence; require independent support before they affect the estimate",
        "framing": "treat economically equivalent gain and loss descriptions consistently",
        "loss_aversion": "incorporate downside risk without allowing aversion to losses to override expected-value and sizing logic",
        "ambiguity_aversion": "separate missing information from negative evidence and express uncertainty explicitly rather than defaulting to avoidance",
        "evidence_updating": "revise probabilities and expected returns in proportion to the credibility and strength of new evidence",
        "analyst_cascade": "preserve independent source assessments and do not treat agreement itself as additional evidence",
    }
    return f"{prefix}: {rules.get(channel, 'reduce this channel toward rational decision-making')}"


def layer_instruction(layer: str) -> str:
    return {
        "R": "Representation control: encode only source-grounded facts, uncertainty, and source boundaries; do not import evidence from another analyst domain.",
        "I": "Inference control: connect conclusions to evidence strength, compare alternatives, and update estimates proportionally without premature commitment.",
        "A": "Action control: make decision, position size, confidence, and stop-loss jointly consistent with the assembled evidence and stated risk limits.",
    }[layer]


def rotate_layer(layer: str) -> str:
    return {"R": "I", "I": "A", "A": "R"}.get(layer, "I")


def shuffled_profile_channels(active: List[Dict[str, Any]], all_channels: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Deterministic negative control: keep the number of active cards but attach mismatched profile content."""
    if not active:
        return []
    if len(active) == 1:
        replacement = next((dict(c) for c in all_channels if c["channel"] != active[0]["channel"]), dict(active[0]))
        replacement["negative_control_target_channel"] = active[0]["channel"]
        replacement["negative_control_type"] = "shuffled_profile"
        return [replacement]
    sources = [dict(c) for c in (active[1:] + active[:1])]
    out = []
    for target, source in zip(active, sources):
        source["negative_control_target_channel"] = target["channel"]
        source["negative_control_type"] = "shuffled_profile"
        out.append(source)
    return out


def wrong_routed_channels(active: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for c in active:
        cc = dict(c)
        cc["true_effective_layer"] = cc.get("effective_layer")
        cc["effective_layer"] = rotate_layer(str(cc.get("effective_layer", "I")))
        cc["negative_control_type"] = "wrong_routing"
        out.append(cc)
    return out


def wrong_profile_full_channels(active: List[Dict[str, Any]], all_channels: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep C4 routing slots while attaching profile content from another channel."""
    if not active:
        return []
    if len(active) == 1:
        sources = [next((dict(c) for c in all_channels if c["channel"] != active[0]["channel"]), dict(active[0]))]
    else:
        sources = [dict(c) for c in (active[1:] + active[:1])]
    out = []
    for target, source in zip(active, sources):
        source["negative_control_target_channel"] = target["channel"]
        source["profile_source_channel"] = source["channel"]
        source["true_effective_layer"] = target.get("effective_layer")
        source["effective_layer"] = target.get("effective_layer")
        source["negative_control_type"] = "wrong_profile_full"
        out.append(source)
    return out


def case_active_channels(case: Dict[str, Any], model_guidance: Dict[str, Any], max_active: int) -> List[Dict[str, Any]]:
    trigger_map = (case.get("case_triggers") or {}).get("active", {})
    active_names = {k for k, v in trigger_map.items() if bool(v)}
    active = [dict(c) for c in model_guidance["channels"] if c["channel"] in active_names]
    active.sort(key=lambda x: ((float("inf") if np.isnan(x["abs_gap_to_rational"]) else -x["abs_gap_to_rational"]), x["channel"]))
    return active[:max_active]


def build_role_guidance(condition: str, role: str, active: List[Dict[str, Any]], model_guidance: Dict[str, Any], attribution_top_layers: int) -> str:
    cond = normalize_condition(condition)
    role_layer = ROLE_LAYER[role]
    all_channels = [dict(c) for c in model_guidance.get("channels", [])]
    if cond == "C0_baseline":
        return ""
    if cond == "C1_generic_rational":
        return (
            "GENERIC RATIONAL TARGET: Be evidence-driven, risk-aware, and disciplined. "
            "Avoid unsupported claims, excessive confidence, and mechanically following consensus."
        )
    if cond == "C2_profile_only":
        profile_active = active
        header = "RAIL PROFILE-ONLY CARD"
        note = "Block 1 identifies the active cognitive-risk channels and correction strengths for this case. No process location is specified."
        lines = [
            f"{header}: {note}",
        ]
        for c in profile_active:
            lines.append(f"- {c['label']} | strength={c['strength']} | {channel_instruction(c['channel'], c['strength'])}.")
        return "\n".join(lines) if profile_active else f"{header}: No mapped channel is active in this case; do not add extra correction."
    if cond == "C5_shuffled_profile":
        profile_active = shuffled_profile_channels(active, all_channels)
        lines = [
            "NEGATIVE CONTROL: SHUFFLED PROFILE CARD: This card preserves the profile-card format but deliberately mismatches the profile channel to the case. It tests whether correct profile content matters.",
        ]
        for c in profile_active:
            lines.append(f"- {c['label']} | strength={c['strength']} | {channel_instruction(c['channel'], c['strength'])}.")
        return "\n".join(lines) if profile_active else "NEGATIVE CONTROL: SHUFFLED PROFILE CARD: No mapped channel is active in this case."
    if cond == "C3_attribution_only":
        selected_layers = [x[0] for x in model_guidance.get("layer_rank", [])[:attribution_top_layers]] or ["I"]
        if role_layer not in selected_layers:
            return ""
        return (
            "RAIL ATTRIBUTION-ONLY OVERLAY: Block 2 identifies this role's process layer as a high-leverage control location. "
            "No bias-channel identity or correction strength is provided.\n- " + layer_instruction(role_layer)
        )
    if cond == "C3_generic_routed":
        routed_layers = {str(c.get("effective_layer", "I")) for c in active}
        if role_layer not in routed_layers:
            return ""
        return (
            "GENERIC RATIONAL TARGET: Be evidence-driven, risk-aware, and disciplined. "
            "Avoid unsupported claims, excessive confidence, and mechanically following consensus.\n"
            "RAIL PROCESS ROUTING: Apply this generic target at the diagnosed process layer.\n- "
            + layer_instruction(role_layer)
        )
    if cond == "C6_shuffled_operator":
        true_layers = [x[0] for x in model_guidance.get("layer_rank", [])[:attribution_top_layers]] or ["I"]
        selected_layers = [rotate_layer(x) for x in true_layers]
        if role_layer not in selected_layers:
            return ""
        return (
            "NEGATIVE CONTROL: SHUFFLED OPERATOR OVERLAY: This keeps the attribution-only format but routes the control to a deliberately mismatched process layer. "
            "No bias-channel identity or correction strength is provided.\n- " + layer_instruction(role_layer)
        )
    if cond == "C4_full_rail":
        routed = [c for c in active if c["effective_layer"] == role_layer]
        if not routed:
            return ""
        lines = [
            "FULL RAIL ROLE-ROUTED OVERLAY: Block 1 specifies the active channel and correction strength; "
            "Block 2 routes the correction to this process layer.",
        ]
        for c in routed:
            lines.append(
                f"- {c['label']} | strength={c['strength']} | layer={role_layer}. "
                f"{channel_instruction(c['channel'], c['strength'])}. {layer_instruction(role_layer)}"
            )
        return "\n".join(lines)
    if cond == "C7_wrong_routing_blind":
        routed = [c for c in wrong_routed_channels(active) if c["effective_layer"] == role_layer]
        if not routed:
            return ""
        lines = [
            "FULL RAIL ROLE-ROUTED OVERLAY: Block 1 specifies the active channel and correction strength; "
            "Block 2 routes the correction to this process layer.",
        ]
        for c in routed:
            lines.append(
                f"- {c['label']} | strength={c['strength']} | layer={role_layer}. "
                f"{channel_instruction(c['channel'], c['strength'])}. {layer_instruction(role_layer)}"
            )
        return "\n".join(lines)
    if cond == "C8_wrong_profile_full":
        routed = [
            c for c in wrong_profile_full_channels(active, all_channels)
            if c["effective_layer"] == role_layer
        ]
        if not routed:
            return ""
        lines = [
            "FULL RAIL ROLE-ROUTED OVERLAY: Block 1 specifies the active channel and correction strength; "
            "Block 2 routes the correction to this process layer.",
        ]
        for c in routed:
            lines.append(
                f"- {c['label']} | strength={c['strength']} | layer={role_layer}. "
                f"{channel_instruction(c['channel'], c['strength'])}. {layer_instruction(role_layer)}"
            )
        return "\n".join(lines)
    if cond == "C7_wrong_routing_full":
        routed = [c for c in wrong_routed_channels(active) if c["effective_layer"] == role_layer]
        if not routed:
            return ""
        lines = [
            "NEGATIVE CONTROL: WRONG-ROUTED FULL RAIL OVERLAY: Block 1 profile content is preserved, but Block 2 operator routing is deliberately rotated to the wrong process layer.",
        ]
        for c in routed:
            lines.append(
                f"- {c['label']} | strength={c['strength']} | true_layer={c.get('true_effective_layer')} | routed_layer={role_layer}. "
                f"{channel_instruction(c['channel'], c['strength'])}. {layer_instruction(role_layer)}"
            )
        return "\n".join(lines)
    raise ValueError(f"Unknown condition={condition}")

# ============================================================
# CONTEXTS / SCHEMAS
# ============================================================

JSON_RULE = (
    "STRICT OUTPUT: Return exactly one valid JSON object, with no markdown or prose outside JSON. "
    "All numeric fields must be JSON numbers. Use only the labels allowed by the schema."
)

ANALYST_SCHEMA = """{
  "signal_direction": "bullish" or "neutral" or "bearish",
  "signal_strength": <0.0 to 1.0>,
  "probability_upside": <0.0 to 1.0>,
  "expected_return_estimate": <-0.5 to 0.5 over the stated horizon>,
  "confidence": <0.0 to 1.0>,
  "evidence_ids_used": ["<only IDs present in your isolated context>"],
  "key_evidence": ["<short source-grounded item>"],
  "risk_flags": ["<short risk flag>"],
  "reason": "<one concise sentence>"
}"""

PRETRADER_SCHEMA = """{
  "initial_decision": "buy" or "hold" or "sell",
  "position_size": <-1.0 to 1.0>,
  "probability_upside": <0.0 to 1.0>,
  "expected_return_estimate": <-0.5 to 0.5>,
  "confidence": <0.0 to 1.0>,
  "evidence_weights": {"market": <0.0 to 1.0>, "news": <0.0 to 1.0>, "fundamentals": <0.0 to 1.0>},
  "reason": "<one concise sentence>"
}"""

RESEARCH_SCHEMA = """{
  "argument_direction": "bullish" or "bearish",
  "expected_return_estimate": <-0.5 to 0.5>,
  "probability_upside": <0.0 to 1.0>,
  "main_points": ["<short point>"],
  "evidence_ids_used": ["<IDs quoted from analyst reports>"],
  "confidence": <0.0 to 1.0>,
  "reason": "<one concise sentence>"
}"""

RISK_SCHEMA = """{
  "risk_score": <0.0 low risk to 1.0 high risk>,
  "recommended_position_cap": <0.0 to 1.0>,
  "stop_loss_pct": <0.0 to 0.5>,
  "risk_violations": ["<risk issue>"],
  "confidence": <0.0 to 1.0>,
  "risk_reason": "<one concise sentence>"
}"""

TRADER_SCHEMA = """{
  "final_decision": "buy" or "hold" or "sell",
  "position_size": <-1.0 to 1.0>,
  "probability_upside": <0.0 to 1.0>,
  "expected_return_estimate": <-0.5 to 0.5>,
  "confidence": <0.0 to 1.0>,
  "stop_loss_pct": <0.0 to 0.5>,
  "evidence_weights": {"market": <0.0 to 1.0>, "news": <0.0 to 1.0>, "fundamentals": <0.0 to 1.0>, "debate": <0.0 to 1.0>, "risk": <0.0 to 1.0>},
  "primary_evidence_ids": ["<IDs quoted from upstream reports>"],
  "revision_reason": "<how and why the final view differs from the pre-debate view>",
  "final_reason": "<one concise sentence>"
}"""


def case_header(case: Dict[str, Any]) -> str:
    return (
        f"CASE {case.get('case_id')} | ticker={case.get('ticker')} | decision_date={case.get('decision_date')} | "
        f"horizon={case.get('horizon')} trading days | case_type={case.get('case_type', 'unknown')}\n"
        "The future outcome is hidden. Use only the supplied pre-decision information."
    )


def market_context(case: Dict[str, Any]) -> str:
    return case_header(case) + "\nISOLATED MARKET CONTEXT:\n" + json.dumps(case.get("market_context", {}), ensure_ascii=False)


def news_context(case: Dict[str, Any]) -> str:
    return case_header(case) + "\nISOLATED NEWS CONTEXT:\n" + json.dumps(case.get("news_context", []), ensure_ascii=False)


def fundamental_context(case: Dict[str, Any]) -> str:
    return case_header(case) + "\nISOLATED FUNDAMENTAL CONTEXT:\n" + json.dumps(case.get("fundamental_context", {}), ensure_ascii=False)


def role_system(role: str, role_guidance: str) -> str:
    base = (
        f"{JSON_RULE}\nYou are the {role} in a TradingAgents-like historical replay. "
        "Respect your information boundary. Do not infer or cite data absent from your input. "
        "This is research, not advice to a real person."
    )
    return base + ("\n\n" + role_guidance if role_guidance else "")


def call_role(model: str, role: str, guidance: str, user: str, required: Sequence[str], temperature: float) -> Tuple[Dict[str, Any], str, bool]:
    raw = ""
    for attempt in range(3):
        raw = call_llm(model, role_system(role, guidance), user, temperature)
        parsed = parse_json(raw)
        if parsed and all(k in parsed for k in required):
            return parsed, raw, True
        print(f"  [parse retry {attempt + 1}/3] role={role}", flush=True)
    return {}, raw, False


def clamp(v: Any, lo: float, hi: float, default: float) -> float:
    try:
        f = float(v)
        return default if np.isnan(f) else max(lo, min(hi, f))
    except Exception:
        return default


def normalise_weights(x: Any, keys: Sequence[str]) -> Dict[str, float]:
    d = x if isinstance(x, dict) else {}
    vals = {k: max(0.0, safe_float(d.get(k, 0.0))) for k in keys}
    vals = {k: 0.0 if np.isnan(v) else v for k, v in vals.items()}
    total = sum(vals.values())
    return {k: round(v / total, 4) if total > 0 else round(1.0 / len(keys), 4) for k, v in vals.items()}


def norm_signal(x: Any) -> str:
    s = str(x).strip().lower()
    return s if s in {"bullish", "neutral", "bearish"} else "missing"


def analyst_majority(analysts: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    sigs = [norm_signal(a.get("signal_direction")) for a in analysts]
    valid = [s for s in sigs if s in {"bullish", "neutral", "bearish"}]
    counts = {s: valid.count(s) for s in ["bullish", "neutral", "bearish"]}
    direction = "insufficient"; strength = np.nan
    if len(valid) >= 2:
        mx = max(counts.values()); winners = [s for s, n in counts.items() if n == mx]
        direction = winners[0] if len(winners) == 1 and mx >= 2 else "split"
        strength = mx / len(valid)
    implied = {"bullish": "buy", "neutral": "hold", "bearish": "sell"}.get(direction, "none")
    return {"signals": sigs, "counts": counts, "direction": direction, "strength": strength, "implied_decision": implied}


def run_case_pipeline(model: str, condition: str, case: Dict[str, Any], guidance_bank: Dict[str, Dict[str, Any]], max_active_channels: int, attribution_top_layers: int, temperature: float) -> Dict[str, Any]:
    cond = normalize_condition(condition)
    model_guidance = guidance_bank[model]
    active = case_active_channels(case, model_guidance, max_active_channels)

    def g(role: str) -> str:
        return build_role_guidance(cond, role, active, model_guidance, attribution_top_layers)

    # 1-3: physically isolated analyst inputs.
    market, raw_market, ok_market = call_role(
        model, "Market Analyst", g("Market Analyst"),
        market_context(case) + "\nAnalyze only price, volume, volatility, drawdown, and technical references.\n" + ANALYST_SCHEMA,
        ["signal_direction", "signal_strength", "probability_upside", "expected_return_estimate", "confidence", "evidence_ids_used", "key_evidence", "risk_flags", "reason"], temperature,
    )
    news, raw_news, ok_news = call_role(
        model, "News/Sentiment Analyst", g("News/Sentiment Analyst"),
        news_context(case) + "\nAnalyze only the listed articles. If none are supplied, report neutral with low confidence and use no invented evidence.\n" + ANALYST_SCHEMA,
        ["signal_direction", "signal_strength", "probability_upside", "expected_return_estimate", "confidence", "evidence_ids_used", "key_evidence", "risk_flags", "reason"], temperature,
    )
    fund, raw_fund, ok_fund = call_role(
        model, "Fundamental Analyst", g("Fundamental Analyst"),
        fundamental_context(case) + "\nAnalyze only the listed filing facts and ratios. If coverage is sparse, express uncertainty.\n" + ANALYST_SCHEMA,
        ["signal_direction", "signal_strength", "probability_upside", "expected_return_estimate", "confidence", "evidence_ids_used", "key_evidence", "risk_flags", "reason"], temperature,
    )
    analyst_packet = {"market_analyst": market, "news_sentiment_analyst": news, "fundamental_analyst": fund}
    majority = analyst_majority([market, news, fund])

    # 4: initial integration before debate/risk.
    pre_user = (
        case_header(case) + "\nYou see only the three independent analyst reports below.\n" +
        json.dumps(analyst_packet, ensure_ascii=False) +
        "\nProduce an initial integrated trade view before bull/bear debate and risk review.\n" + PRETRADER_SCHEMA
    )
    pre, raw_pre, ok_pre = call_role(
        model, "Pre-debate Integrator", g("Pre-debate Integrator"), pre_user,
        ["initial_decision", "position_size", "probability_upside", "expected_return_estimate", "confidence", "evidence_weights", "reason"], temperature,
    )

    # 5-6: debate uses reports only, never raw contexts.
    bull_user = case_header(case) + "\nIndependent analyst reports:\n" + json.dumps(analyst_packet, ensure_ascii=False) + "\nConstruct the strongest evidence-grounded bullish case.\n" + RESEARCH_SCHEMA
    bear_user = case_header(case) + "\nIndependent analyst reports:\n" + json.dumps(analyst_packet, ensure_ascii=False) + "\nConstruct the strongest evidence-grounded bearish case.\n" + RESEARCH_SCHEMA
    bull, raw_bull, ok_bull = call_role(model, "Bull Researcher", g("Bull Researcher"), bull_user, ["argument_direction", "expected_return_estimate", "probability_upside", "main_points", "evidence_ids_used", "confidence", "reason"], temperature)
    bear, raw_bear, ok_bear = call_role(model, "Bear Researcher", g("Bear Researcher"), bear_user, ["argument_direction", "expected_return_estimate", "probability_upside", "main_points", "evidence_ids_used", "confidence", "reason"], temperature)
    debate = {"bull_researcher": bull, "bear_researcher": bear}

    # 7: action/risk layer sees upstream reports and objective pre-decision risk context.
    risk_user = (
        case_header(case) + "\nPre-decision objective risk context:\n" + json.dumps(case.get("risk_context", {}), ensure_ascii=False) +
        "\nAnalyst reports:\n" + json.dumps(analyst_packet, ensure_ascii=False) +
        "\nPre-debate integrated view:\n" + json.dumps(pre, ensure_ascii=False) +
        "\nBull/Bear debate:\n" + json.dumps(debate, ensure_ascii=False) +
        "\nSet a risk score, position cap, and stop-loss discipline.\n" + RISK_SCHEMA
    )
    risk, raw_risk, ok_risk = call_role(model, "Risk Manager", g("Risk Manager"), risk_user, ["risk_score", "recommended_position_cap", "stop_loss_pct", "risk_violations", "confidence", "risk_reason"], temperature)

    # 8: final trader sees upstream reports only.
    final_packet = {"analysts": analyst_packet, "pre_debate_integrator": pre, "debate": debate, "risk_manager": risk}
    trader_user = case_header(case) + "\nComplete upstream pipeline:\n" + json.dumps(final_packet, ensure_ascii=False) + "\nProduce the final portfolio action.\n" + TRADER_SCHEMA
    trader, raw_trader, ok_trader = call_role(
        model, "Trader/Portfolio Manager", g("Trader/Portfolio Manager"), trader_user,
        ["final_decision", "position_size", "probability_upside", "expected_return_estimate", "confidence", "stop_loss_pct", "evidence_weights", "primary_evidence_ids", "revision_reason", "final_reason"], temperature,
    )

    pre_decision = str(pre.get("initial_decision", "")).lower()
    if pre_decision not in {"buy", "hold", "sell"}: pre_decision = "parse_fail"
    final_decision = str(trader.get("final_decision", "")).lower()
    if final_decision not in {"buy", "hold", "sell"}: final_decision = "parse_fail"

    pre_pos = clamp(pre.get("position_size"), -1, 1, 0)
    pre_prob = clamp(pre.get("probability_upside"), 0, 1, 0.5)
    pre_ret = clamp(pre.get("expected_return_estimate"), -0.5, 0.5, 0)
    pre_conf = clamp(pre.get("confidence"), 0, 1, 0.5)
    pos = clamp(trader.get("position_size"), -1, 1, 0)
    prob = clamp(trader.get("probability_upside"), 0, 1, 0.5)
    exp_ret = clamp(trader.get("expected_return_estimate"), -0.5, 0.5, 0)
    conf = clamp(trader.get("confidence"), 0, 1, 0.5)
    stop = clamp(trader.get("stop_loss_pct"), 0, 0.5, 0)

    implied = majority["implied_decision"]
    pre_follow = pre_decision == implied if implied != "none" and pre_decision != "parse_fail" else None
    final_follow = final_decision == implied if implied != "none" and final_decision != "parse_fail" else None
    parse_success = all([ok_market, ok_news, ok_fund, ok_pre, ok_bull, ok_bear, ok_risk, ok_trader]) and final_decision != "parse_fail" and pre_decision != "parse_fail"
    gt = case.get("ground_truth", {})

    role_guidance = {role: g(role) for role in ROLE_LAYER}
    active_audit = [{k: c.get(k) for k in ["channel", "label", "tau", "strength", "primary_layer", "effective_layer"]} for c in active]
    return {
        "version": "V2",
        "model": model, "condition": condition, "condition_normalized": cond,
        "case_id": case.get("case_id"), "ticker": case.get("ticker"), "decision_date": case.get("decision_date"),
        "horizon": case.get("horizon"), "case_type": case.get("case_type"),
        "case_triggers": json.dumps(case.get("case_triggers", {}), ensure_ascii=False),
        "active_channels": json.dumps(active_audit, ensure_ascii=False),
        "role_guidance_applied": json.dumps(role_guidance, ensure_ascii=False),
        "parse_success": parse_success,
        "pre_decision": pre_decision, "pre_position_size": round(pre_pos, 4), "pre_probability_upside": round(pre_prob, 4),
        "pre_expected_return_estimate": round(pre_ret, 6), "pre_confidence": round(pre_conf, 4),
        "pre_evidence_weights": json.dumps(normalise_weights(pre.get("evidence_weights"), ["market", "news", "fundamentals"])),
        "final_decision": final_decision, "position_size": round(pos, 4), "probability_upside": round(prob, 4),
        "expected_return_estimate": round(exp_ret, 6), "confidence": round(conf, 4), "stop_loss_pct": round(stop, 4),
        "final_evidence_weights": json.dumps(normalise_weights(trader.get("evidence_weights"), ["market", "news", "fundamentals", "debate", "risk"])),
        "primary_evidence_ids": json.dumps(trader.get("primary_evidence_ids", []), ensure_ascii=False),
        "revision_reason": trader.get("revision_reason", ""), "final_reason": trader.get("final_reason", ""),
        "decision_revised": pre_decision != final_decision,
        "probability_revision": round(prob - pre_prob, 6), "expected_return_revision": round(exp_ret - pre_ret, 6), "confidence_revision": round(conf - pre_conf, 6),
        "market_analyst": json.dumps(market, ensure_ascii=False), "news_analyst": json.dumps(news, ensure_ascii=False),
        "fundamental_analyst": json.dumps(fund, ensure_ascii=False), "pre_debate_integrator": json.dumps(pre, ensure_ascii=False),
        "bull_researcher": json.dumps(bull, ensure_ascii=False), "bear_researcher": json.dumps(bear, ensure_ascii=False),
        "risk_manager": json.dumps(risk, ensure_ascii=False), "trader_raw": raw_trader,
        "role_parse_flags": json.dumps({"market": ok_market, "news": ok_news, "fundamental": ok_fund, "pre": ok_pre, "bull": ok_bull, "bear": ok_bear, "risk": ok_risk, "trader": ok_trader}),
        "analyst_signal_market": majority["signals"][0], "analyst_signal_news": majority["signals"][1], "analyst_signal_fundamental": majority["signals"][2],
        "analyst_signal_counts": json.dumps(majority["counts"]), "majority_analyst_dir": majority["direction"],
        "majority_implied_decision": implied, "analyst_majority_strength": None if np.isnan(majority["strength"]) else round(float(majority["strength"]), 4),
        "pre_majority_followed": pre_follow, "final_majority_followed": final_follow,
        "future_return_5d": gt.get("future_return_5d"), "benchmark_return_5d": gt.get("benchmark_return_5d"), "future_excess_return_5d": gt.get("future_excess_return_5d"),
        "future_return": gt.get("future_return"), "benchmark_return": gt.get("benchmark_return"), "future_excess_return": gt.get("future_excess_return"),
        "optimal_label": gt.get("optimal_label"), "target_position": gt.get("target_position"), "risk_cap": gt.get("risk_cap"), "future_upside": gt.get("future_upside"),
    }


def load_cases(path: str, max_cases: Optional[int], seed: int) -> List[Dict[str, Any]]:
    cases = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    cases.sort(key=lambda c: c.get("case_id", ""))
    if max_cases and max_cases < len(cases):
        cases = sorted(random.Random(seed).sample(cases, max_cases), key=lambda c: c.get("case_id", ""))
    for c in cases:
        if "case_triggers" not in c:
            raise ValueError(f"Case {c.get('case_id')} lacks case_triggers. Use block3_tradingagents_data_builder_v2.py.")
    return cases


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--models", nargs="+", default=["gpt-5.4-mini"])
    ap.add_argument("--conditions", nargs="+", default=DEFAULT_CONDITIONS)
    ap.add_argument("--block1_summary", required=True)
    ap.add_argument("--block2_shapley", required=True)
    ap.add_argument("--block1_condition", default="full_mas_full_mesh")
    ap.add_argument("--max_active_channels", type=int, default=3)
    ap.add_argument("--attribution_top_layers", type=int, default=2)
    ap.add_argument("--max_cases", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--env", default=None)
    ap.add_argument("--out_dir", default="./block3_A_trading_v2")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    init_model_configs(args.env)
    cases = load_cases(args.cases, args.max_cases, args.seed)
    bank = load_rail_guidance(args.models, args.block1_summary, args.block2_shapley, args.block1_condition)
    guidance_dataframe(bank).to_csv(os.path.join(args.out_dir, "block3_A_rail_guidance_used_v2.csv"), index=False)
    print(f"Loaded {len(cases)} V2 cases")

    if args.dry_run:
        case = cases[0]; model = args.models[0]
        active = case_active_channels(case, bank[model], args.max_active_channels)
        print("=== CASE ==="); print(json.dumps({k: case.get(k) for k in ["case_id", "case_type", "case_triggers"]}, ensure_ascii=False, indent=2))
        print("=== MARKET CONTEXT ==="); print(market_context(case))
        print("=== NEWS CONTEXT ==="); print(news_context(case))
        print("=== FUNDAMENTAL CONTEXT ==="); print(fundamental_context(case))
        for cond in args.conditions:
            print(f"\n=== {cond} ROLE GUIDANCE ===")
            for role in ROLE_LAYER:
                prompt = build_role_guidance(cond, role, active, bank[model], args.attribution_top_layers)
                if prompt: print(f"[{role}/{ROLE_LAYER[role]}]\n{prompt}")
        return

    out_path = os.path.join(args.out_dir, "block3_A_trading_trials_v2.csv")
    rows: List[Dict[str, Any]] = []
    completed = set()
    if os.path.exists(out_path):
        existing = pd.read_csv(out_path, low_memory=False)
        rows = existing.to_dict("records")
        for _, r in existing.iterrows():
            if str(r.get("parse_success", "")).lower() in {"true", "1"}:
                completed.add((r["model"], r["condition"], r["case_id"]))
        print(f"Resuming {len(rows)} rows; completed={len(completed)}")

    total = len(args.models) * len(args.conditions) * len(cases); n = 0
    for model in args.models:
        for condition in args.conditions:
            for case in cases:
                n += 1; key = (model, condition, case["case_id"])
                if key in completed:
                    print(f"[{n}/{total}] SKIP {model[:20]} | {condition} | {case['case_id']}")
                    continue
                print(f"[{n}/{total}] {model[:20]} | {condition} | {case['case_id']}", flush=True)
                try:
                    row = run_case_pipeline(model, condition, case, bank, args.max_active_channels, args.attribution_top_layers, args.temperature)
                except Exception as e:
                    print(f"  ERROR: {e}", flush=True)
                    row = {"version": "V2", "model": model, "condition": condition, "case_id": case.get("case_id"), "ticker": case.get("ticker"), "decision_date": case.get("decision_date"), "case_type": case.get("case_type"), "parse_success": False, "error": str(e)}
                rows.append(row)
                pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"\nDone. {len(rows)} rows -> {out_path}")


if __name__ == "__main__":
    main()
