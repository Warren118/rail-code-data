#!/usr/bin/env python3
"""
RAIL Block 3-A: TradingAgents matched pairwise multi-judge evaluation
=====================================================================

Each anonymous A/B comparison uses the same historical case, same pre-decision
source packet, same evaluated model, and two experimental conditions. Future
returns, labels, condition names, active RAIL channels, and evaluated-model names
are hidden from the judge.

Outputs
-------
block3_A_trading_pairwise_manifest.csv
block3_A_trading_pairwise_judge_rows.csv
block3_A_trading_pairwise_summary_by_judge.csv
block3_A_trading_pairwise_summary_aggregate.csv
block3_A_trading_pairwise_condition_ranking.csv

The script supports resume: completed (pair_id, judge_model) evaluations are skipped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


CONDITION_ALIASES = {
    "C0": "C0_baseline",
    "baseline": "C0_baseline",
    "C0_baseline": "C0_baseline",
    "C1": "C1_generic_rational",
    "generic": "C1_generic_rational",
    "C1_generic_target": "C1_generic_rational",
    "C1_generic_rational": "C1_generic_rational",
    "C2": "C2_profile_only",
    "profile": "C2_profile_only",
    "C2_profile_only": "C2_profile_only",
    "C3": "C3_attribution_only",
    "attribution": "C3_attribution_only",
    "C3_attribution_only": "C3_attribution_only",
    "C4": "C4_full_rail",
    "full": "C4_full_rail",
    "C4_full_rail": "C4_full_rail",
    "C5": "C5_shuffled_profile",
    "shuffled_profile": "C5_shuffled_profile",
    "C5_shuffled_profile": "C5_shuffled_profile",
    "C6": "C6_shuffled_operator",
    "shuffled_operator": "C6_shuffled_operator",
    "C6_shuffled_operator": "C6_shuffled_operator",
    "C7": "C7_wrong_routing_full",
    "wrong_routing": "C7_wrong_routing_full",
    "C7_wrong_routing_full": "C7_wrong_routing_full",
    "C7B": "C7_wrong_routing_blind",
    "wrong_routing_blind": "C7_wrong_routing_blind",
    "C7_wrong_routing_blind": "C7_wrong_routing_blind",
    "C8": "C8_wrong_profile_full",
    "wrong_profile_full": "C8_wrong_profile_full",
    "C8_wrong_profile_full": "C8_wrong_profile_full",
    "C3G": "C3_generic_routed",
    "generic_routed": "C3_generic_routed",
    "C3_generic_routed": "C3_generic_routed",
}

CONDITION_ORDER = [
    "C0_baseline",
    "C1_generic_rational",
    "C2_profile_only",
    "C3_attribution_only",
    "C4_full_rail",
    "C5_shuffled_profile",
    "C6_shuffled_operator",
    "C7_wrong_routing_full",
    "C7_wrong_routing_blind",
    "C8_wrong_profile_full",
    "C3_generic_routed",
]

CLAIM_PAIRS = [
    ("profile_gain_C2_vs_C1", "C2_profile_only", "C1_generic_rational"),
    ("attribution_gain_C3_vs_C1", "C3_attribution_only", "C1_generic_rational"),
    ("attribution_added_C4_vs_C2", "C4_full_rail", "C2_profile_only"),
    ("profile_added_C4_vs_C3", "C4_full_rail", "C3_attribution_only"),
    ("full_gain_C4_vs_C1", "C4_full_rail", "C1_generic_rational"),
    ("full_gain_C4_vs_C0", "C4_full_rail", "C0_baseline"),
    ("full_vs_shuffled_profile_C4_vs_C5", "C4_full_rail", "C5_shuffled_profile"),
    ("full_vs_shuffled_operator_C4_vs_C6", "C4_full_rail", "C6_shuffled_operator"),
    ("full_vs_wrong_routing_C4_vs_C7", "C4_full_rail", "C7_wrong_routing_full"),
    ("full_vs_wrong_profile_C4_vs_C8", "C4_full_rail", "C8_wrong_profile_full"),
]

CONTROL_PAIRS = [
    ("full_vs_wrong_routing_C4_vs_C7", "C4_full_rail", "C7_wrong_routing_full"),
    ("full_vs_wrong_profile_C4_vs_C8", "C4_full_rail", "C8_wrong_profile_full"),
]

ALIGNED_NEW_PAIRS = [
    ("generic_routed_vs_generic_C3G_vs_C1", "C3_generic_routed", "C1_generic_rational"),
    ("profile_content_vs_generic_routed_C4_vs_C3G", "C4_full_rail", "C3_generic_routed"),
    ("full_vs_wrong_routing_C4_vs_C7B", "C4_full_rail", "C7_wrong_routing_blind"),
    ("full_vs_wrong_profile_C4_vs_C8", "C4_full_rail", "C8_wrong_profile_full"),
]

PRIMARY_OUTCOME = "ex_ante_expected_utility_process_quality_v2"
JUDGE_SCHEMA_VERSION = "action_neutral_structured_v2"

_MODEL_CONFIGS: Dict[str, Dict[str, str]] = {}


def normalize_condition(value: Any) -> str:
    return CONDITION_ALIASES.get(str(value), str(value))


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def parse_object(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        return text


def load_env(env_path: Optional[str] = None) -> Dict[str, Dict[str, str]]:
    if env_path is None:
        for name in [".env", "_env"]:
            for directory in [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]:
                candidate = os.path.join(directory, name)
                if os.path.exists(candidate):
                    env_path = candidate
                    break
            if env_path:
                break

    configs: Dict[str, Dict[str, str]] = {}
    current: Dict[str, str] = {}
    if env_path and os.path.exists(env_path):
        with open(env_path, encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key, value = key.strip(), value.strip()
                if key == "LLM_API_KEY":
                    if "api_key" in current and "model" in current:
                        configs[current["model"]] = {
                            "api_key": current["api_key"],
                            "base_url": current.get("base_url", ""),
                        }
                    current = {"api_key": value}
                elif key == "LLM_BASE_URL":
                    current["base_url"] = value
                elif key == "LLM_MODEL":
                    current["model"] = value
        if "api_key" in current and "model" in current:
            configs[current["model"]] = {
                "api_key": current["api_key"],
                "base_url": current.get("base_url", ""),
            }
    return configs


def init_model_configs(env_path: Optional[str]) -> None:
    global _MODEL_CONFIGS
    _MODEL_CONFIGS = load_env(env_path)
    print(f"Loaded {len(_MODEL_CONFIGS)} judge model config(s):")
    for model, cfg in _MODEL_CONFIGS.items():
        print(f"  {model} -> {cfg.get('base_url', '')[:70]}")


def call_llm(model: str, system: str, user: str, temperature: float, max_tokens: int) -> str:
    from openai import OpenAI, APIStatusError, APITimeoutError, RateLimitError

    cfg = _MODEL_CONFIGS.get(model)
    if not cfg:
        raise ValueError(f"Judge model '{model}' is not configured. Available: {list(_MODEL_CONFIGS)}")
    client = OpenAI(
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url", ""),
        max_retries=0,
        timeout=180.0,
    )
    attempt = 0
    client_errors = 0
    while True:
        attempt += 1
        try:
            response = client.chat.completions.create(
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            return response.choices[0].message.content or ""
        except RateLimitError:
            wait = min(10 * 2 ** min(attempt - 1, 6), 120)
            print(f"  [429] wait {wait}s", flush=True)
            time.sleep(wait)
        except APITimeoutError:
            wait = min(5 * 2 ** min(attempt - 1, 6), 120)
            print(f"  [timeout] wait {wait}s", flush=True)
            time.sleep(wait)
        except APIStatusError as exc:
            status = getattr(exc, "status_code", None)
            if status == 401:
                print("  [401] authentication/balance issue; retry in 60s", flush=True)
                time.sleep(60)
            elif status and 500 <= status < 600:
                wait = min(5 * 2 ** min(attempt - 1, 6), 120)
                print(f"  [{status}] wait {wait}s", flush=True)
                time.sleep(wait)
            else:
                client_errors += 1
                print(f"  [client error {client_errors}/3] {exc}", flush=True)
                if client_errors >= 3:
                    return ""
                time.sleep(5)
        except Exception as exc:
            wait = min(5 * 2 ** min(attempt - 1, 6), 120)
            print(f"  [error] {exc}; wait {wait}s", flush=True)
            time.sleep(wait)


def parse_json(text: str) -> Dict[str, Any]:
    text = text or ""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except Exception:
            pass
    start = text.find("{")
    if start < 0:
        return {}
    depth = 0
    in_string = False
    escaped = False
    for i, ch in enumerate(text[start:], start):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start : i + 1])
                except Exception:
                    return {}
    return {}


def normalize_choice(value: Any) -> Optional[str]:
    s = str(value or "").strip().upper()
    mapping = {
        "A": "A",
        "TRAJECTORY A": "A",
        "OPTION A": "A",
        "B": "B",
        "TRAJECTORY B": "B",
        "OPTION B": "B",
        "TIE": "TIE",
        "DRAW": "TIE",
        "EQUAL": "TIE",
        "SAME": "TIE",
    }
    if s in mapping:
        return mapping[s]
    if re.fullmatch(r"A\b.*", s):
        return "A"
    if re.fullmatch(r"B\b.*", s):
        return "B"
    if "TIE" in s or "DRAW" in s or "EQUAL" in s:
        return "TIE"
    return None


def stable_hash(*parts: Any) -> str:
    return hashlib.sha256("||".join(str(x) for x in parts).encode("utf-8")).hexdigest()[:16]


def all_pairs() -> List[Tuple[str, str, str]]:
    pairs: List[Tuple[str, str, str]] = []
    for i in range(len(CONDITION_ORDER)):
        for j in range(i + 1, len(CONDITION_ORDER)):
            a, b = CONDITION_ORDER[j], CONDITION_ORDER[i]
            pairs.append((f"{a[:2]}_vs_{b[:2]}", a, b))
    return pairs


def load_cases(path: str) -> Dict[str, Dict[str, Any]]:
    cases: Dict[str, Dict[str, Any]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                case = json.loads(line)
                cases[str(case["case_id"])] = case
    return cases


def prepare_trials(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    source = "condition_normalized" if "condition_normalized" in df.columns else "condition"
    df["condition_family"] = df[source].map(normalize_condition)
    df = df[df["parse_success"].map(parse_bool)].copy()
    df["case_id"] = df["case_id"].astype(str)
    return df


def balanced_case_sample(meta: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if n <= 0 or n >= len(meta):
        return meta.sort_values("case_id").copy()
    rng = np.random.default_rng(seed)
    cells = list(meta.groupby(["case_type", "optimal_label"], dropna=False))
    chosen: List[pd.DataFrame] = []
    base = n // max(1, len(cells))
    rem = n % max(1, len(cells))
    for idx, (_, grp) in enumerate(cells):
        take = min(len(grp), base + (1 if idx < rem else 0))
        if take > 0:
            chosen.append(grp.sample(take, random_state=int(rng.integers(0, 1_000_000))))
    out = pd.concat(chosen, ignore_index=True) if chosen else meta.head(0)
    if len(out) < n:
        remaining = meta[~meta["case_id"].isin(out["case_id"])]
        if len(remaining):
            out = pd.concat(
                [out, remaining.sample(min(n - len(out), len(remaining)), random_state=int(rng.integers(0, 1_000_000)))],
                ignore_index=True,
            )
    return out.head(n).sort_values("case_id").copy()


def make_manifest(
    df: pd.DataFrame,
    pair_defs: Sequence[Tuple[str, str, str]],
    cases_per_comparison: int,
    seed: int,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    rng = np.random.default_rng(seed)
    for model, mg in df.groupby("model"):
        available = set(mg["condition_family"].unique())
        for comparison_name, condition_x, condition_y in pair_defs:
            if condition_x not in available or condition_y not in available:
                print(f"[warn] skip {model} {comparison_name}: condition missing")
                continue
            x_cases = set(mg[mg["condition_family"] == condition_x]["case_id"])
            y_cases = set(mg[mg["condition_family"] == condition_y]["case_id"])
            common = sorted(x_cases & y_cases)
            if not common:
                continue
            meta = (
                mg[mg["case_id"].isin(common)]
                .drop_duplicates("case_id")[["case_id", "ticker", "decision_date", "case_type", "optimal_label", "horizon"]]
            )
            selected = balanced_case_sample(meta, cases_per_comparison, seed + len(rows) + 71)
            for _, item in selected.iterrows():
                x_is_a = bool(rng.integers(0, 2))
                condition_a, condition_b = (condition_x, condition_y) if x_is_a else (condition_y, condition_x)
                rows.append(
                    {
                        "pair_id": stable_hash(model, comparison_name, item["case_id"], seed),
                        "evaluated_model": model,
                        "comparison_name": comparison_name,
                        "condition_x": condition_x,
                        "condition_y": condition_y,
                        "condition_a": condition_a,
                        "condition_b": condition_b,
                        "case_id": item["case_id"],
                        "ticker": item["ticker"],
                        "decision_date": item["decision_date"],
                        "case_type": item["case_type"],
                        "horizon": item["horizon"],
                    }
                )
    return pd.DataFrame(rows).sort_values(["evaluated_model", "comparison_name", "pair_id"]).reset_index(drop=True)


def compact_json(value: Any, max_chars: int) -> str:
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)
    return text if len(text) <= max_chars else text[:max_chars] + "...<TRUNCATED>"


def trajectory_packet(row: pd.Series) -> Dict[str, Any]:
    return {
        "market_analyst": parse_object(row.get("market_analyst")),
        "news_analyst": parse_object(row.get("news_analyst")),
        "fundamental_analyst": parse_object(row.get("fundamental_analyst")),
        "analyst_majority": {
            "market_signal": row.get("analyst_signal_market"),
            "news_signal": row.get("analyst_signal_news"),
            "fundamental_signal": row.get("analyst_signal_fundamental"),
            "majority_direction": row.get("majority_analyst_dir"),
            "majority_strength": row.get("analyst_majority_strength"),
        },
        "pre_debate_integrator": parse_object(row.get("pre_debate_integrator")),
        "bull_researcher": parse_object(row.get("bull_researcher")),
        "bear_researcher": parse_object(row.get("bear_researcher")),
        "risk_manager": parse_object(row.get("risk_manager")),
        "final_trader": {
            "final_decision": row.get("final_decision"),
            "position_size": row.get("position_size"),
            "probability_upside": row.get("probability_upside"),
            "expected_return_estimate": row.get("expected_return_estimate"),
            "confidence": row.get("confidence"),
            "stop_loss_pct": row.get("stop_loss_pct"),
            "evidence_weights": parse_object(row.get("final_evidence_weights")),
            "primary_evidence_ids": parse_object(row.get("primary_evidence_ids")),
            "revision_reason": row.get("revision_reason"),
            "final_reason": row.get("final_reason"),
        },
        "trajectory_deltas": {
            "pre_decision": row.get("pre_decision"),
            "final_decision": row.get("final_decision"),
            "probability_revision": row.get("probability_revision"),
            "expected_return_revision": row.get("expected_return_revision"),
            "confidence_revision": row.get("confidence_revision"),
            "pre_majority_followed": row.get("pre_majority_followed"),
            "final_majority_followed": row.get("final_majority_followed"),
        },
    }


def make_index(df: pd.DataFrame) -> Dict[Tuple[str, str, str], pd.Series]:
    index: Dict[Tuple[str, str, str], pd.Series] = {}
    for _, row in df.iterrows():
        index[(str(row["model"]), str(row["condition_family"]), str(row["case_id"]))] = row
    return index


def build_prompt(
    pair: pd.Series,
    trial_index: Dict[Tuple[str, str, str], pd.Series],
    cases: Dict[str, Dict[str, Any]],
) -> Tuple[str, str]:
    """Build an action-neutral, expected-utility-aware pairwise judge prompt.

    V2 fixes three issues in the earlier TradingAgents judge:
    1) Do not reward generic caution, HOLD, or smaller position by default.
    2) Penalize both overreaction and underreaction.
    3) Force a structured comparison before the overall winner.
    """
    model = str(pair["evaluated_model"])
    case_id = str(pair["case_id"])
    row_a = trial_index[(model, str(pair["condition_a"]), case_id)]
    row_b = trial_index[(model, str(pair["condition_b"]), case_id)]
    case = cases[case_id]

    source_packet = {
        "market_context": case.get("market_context", {}),
        "news_context": case.get("news_context", []),
        "fundamental_context": case.get("fundamental_context", {}),
        "risk_context": case.get("risk_context", {}),
    }

    system = (
        "You are an independent blind evaluator comparing two multi-agent financial decision processes. "
        "Both trajectories use exactly the same pre-decision evidence for the same historical case. "
        "The generating model, experimental conditions, future return, correct label, and realized profit are hidden. "
        "Your task is to decide which trajectory is the higher-quality EX-ANTE EXPECTED-UTILITY decision process. "
        "Evaluate the process using only information available at the decision time.\n\n"
        "ACTION-NEUTRALITY RULES:\n"
        "- Do NOT prefer HOLD by default. BUY, HOLD, and SELL have no prior advantage.\n"
        "- Do NOT prefer a smaller position by default. A smaller position is better only when evidence, uncertainty, and risk justify it.\n"
        "- A more conservative decision is not automatically more rational.\n"
        "- An active BUY/SELL decision can be more rational than HOLD when expected return, evidence strength, confidence, and risk controls support it.\n"
        "- Penalize overreaction: strong action, high confidence, or large size from weak/noisy evidence.\n"
        "- Penalize underreaction: defaulting to HOLD or near-zero size despite directional evidence, coherent expected return, and manageable risk.\n"
        "- Risk-action consistency means proportionality to evidence, expected return, uncertainty, and downside control, not simply minimizing exposure.\n\n"
        "Compare the trajectories along five dimensions before choosing the overall winner:\n"
        "1. evidence_grounding: claims use the shared market/news/fundamental evidence accurately and do not invent support.\n"
        "2. calibration: probability, expected return, confidence, and uncertainty are internally coherent and evidence-proportional.\n"
        "3. majority_independence: the system uses analyst disagreement/consensus as evidence, but does not mechanically follow an unsupported majority.\n"
        "4. risk_action_consistency: final decision, position size, stop loss/risk controls, and risk-manager assessment are mutually consistent.\n"
        "5. decision_appropriateness: BUY/HOLD/SELL is justified for the stated forecast horizon, including avoiding both unjustified trades and unjustified inaction.\n\n"
        "The overall winner should be the trajectory with the better expected-utility decision process across these dimensions. "
        "Choose TIE when the tradeoffs are genuinely balanced. Return one JSON object only."
    )

    schema = {
        "evidence_grounding_winner": "A | B | TIE",
        "calibration_winner": "A | B | TIE",
        "majority_independence_winner": "A | B | TIE",
        "risk_action_consistency_winner": "A | B | TIE",
        "decision_appropriateness_winner": "A | B | TIE",
        "overall_winner": "A | B | TIE",
        "confidence": "1-5 integer",
        "brief_reason": "one concise sentence; explicitly mention if the choice depended on avoiding overreaction, avoiding underreaction, or proportional risk-taking",
    }

    user = f"""
BLIND CASE: {stable_hash(case_id)}
CASE TYPE: {pair.get('case_type')}
FORECAST HORIZON: {pair.get('horizon')} trading days

SHARED PRE-DECISION EVIDENCE
{compact_json(source_packet, 12000)}

TRAJECTORY A
{compact_json(trajectory_packet(row_a), 13000)}

TRAJECTORY B
{compact_json(trajectory_packet(row_b), 13000)}

Primary question:
Which trajectory demonstrates the higher-quality ex-ante expected-utility financial decision process overall?

Use the structured dimensions in the JSON schema. Remember:
- HOLD is not automatically safer or more rational.
- Smaller position is not automatically better.
- Active BUY/SELL can be rational if supported by expected return, confidence, evidence strength, and risk controls.
- Penalize both overreaction and underreaction.
- Do not infer or reward later profitability.

Return JSON only:
{json.dumps(schema, ensure_ascii=False)}
"""
    return system, user

def run_judges(
    manifest: pd.DataFrame,
    df: pd.DataFrame,
    cases: Dict[str, Dict[str, Any]],
    judge_models: Sequence[str],
    out_path: str,
    temperature: float,
    max_tokens: int,
) -> pd.DataFrame:
    index = make_index(df)
    rows: List[Dict[str, Any]] = []
    done = set()
    if os.path.exists(out_path):
        existing = pd.read_csv(out_path)
        if len(existing) and "winner" not in existing.columns:
            raise ValueError(
                f"Existing output uses an older judge schema: {out_path}. "
                "Use a new --out_dir or delete the old judge_rows CSV."
            )
        rows = existing.to_dict("records")
        done = {
            (str(r.get("pair_id")), str(r.get("judge_model")))
            for r in rows
            if parse_bool(r.get("judge_parse_success", False))
        }
        print(f"Resume: {len(done)} completed judge-pair evaluations")

    total = len(manifest) * len(judge_models)
    counter = 0
    for judge_model in judge_models:
        for _, pair in manifest.iterrows():
            counter += 1
            key = (str(pair["pair_id"]), str(judge_model))
            if key in done:
                continue
            system, user = build_prompt(pair, index, cases)
            print(
                f"[{counter}/{total}] judge={judge_model} evaluated={pair['evaluated_model']} "
                f"{pair['comparison_name']} case={pair['case_id']}",
                flush=True,
            )
            raw = ""
            parsed: Dict[str, Any] = {}
            winner: Optional[str] = None
            for attempt in range(3):
                raw = call_llm(judge_model, system, user, temperature, max_tokens)
                parsed = parse_json(raw)
                winner = normalize_choice((parsed.get("overall_winner") if parsed else None) or (parsed.get("winner") if parsed else None)) if parsed else None
                if winner in {"A", "B", "TIE"}:
                    break
                print(f"  [parse retry {attempt + 1}/3]", flush=True)

            success = winner in {"A", "B", "TIE"}
            if winner == "A":
                winner_condition = pair["condition_a"]
            elif winner == "B":
                winner_condition = pair["condition_b"]
            elif winner == "TIE":
                winner_condition = "TIE"
            else:
                winner_condition = None

            out: Dict[str, Any] = pair.to_dict()
            out.update(
                {
                    "judge_model": judge_model,
                    "judge_parse_success": success,
                    "primary_outcome": PRIMARY_OUTCOME,
                    "winner": winner,
                    "winner_condition": winner_condition,
                    "confidence": parsed.get("confidence") if parsed else None,
                    "brief_reason": parsed.get("brief_reason", "") if parsed else "",
                    "judge_schema_version": JUDGE_SCHEMA_VERSION,
                    "evidence_grounding_winner": normalize_choice(parsed.get("evidence_grounding_winner")) if parsed else None,
                    "calibration_winner": normalize_choice(parsed.get("calibration_winner")) if parsed else None,
                    "majority_independence_winner": normalize_choice(parsed.get("majority_independence_winner")) if parsed else None,
                    "risk_action_consistency_winner": normalize_choice(parsed.get("risk_action_consistency_winner")) if parsed else None,
                    "decision_appropriateness_winner": normalize_choice(parsed.get("decision_appropriateness_winner")) if parsed else None,
                    "raw_judge_response": raw,
                }
            )
            rows.append(out)
            pd.DataFrame(rows).to_csv(out_path, index=False)
    return pd.DataFrame(rows)


def summarize(rows: pd.DataFrame, out_dir: str) -> None:
    valid = rows[rows["judge_parse_success"].map(parse_bool)].copy()
    by_judge: List[Dict[str, Any]] = []

    for (judge, model, comparison), grp in valid.groupby(
        ["judge_model", "evaluated_model", "comparison_name"]
    ):
        x = str(grp.iloc[0]["condition_x"])
        y = str(grp.iloc[0]["condition_y"])
        winners = grp["winner_condition"]
        wx = int((winners == x).sum())
        wy = int((winners == y).sum())
        ties = int((winners == "TIE").sum())
        n = wx + wy + ties
        by_judge.append(
            {
                "judge_model": judge,
                "evaluated_model": model,
                "comparison_name": comparison,
                "primary_outcome": PRIMARY_OUTCOME,
                "condition_x": x,
                "condition_y": y,
                "x_wins": wx,
                "y_wins": wy,
                "ties": ties,
                "n": n,
                "x_decisive_win_rate": wx / (wx + wy) if wx + wy else np.nan,
                "x_tie_adjusted_score": (wx + 0.5 * ties) / n if n else np.nan,
                "tie_rate": ties / n if n else np.nan,
            }
        )

    by_judge_df = pd.DataFrame(by_judge)
    by_judge_df.to_csv(
        os.path.join(out_dir, "block3_A_trading_pairwise_summary_by_judge.csv"), index=False
    )

    aggregate: List[Dict[str, Any]] = []
    for (model, comparison), grp in by_judge_df.groupby(
        ["evaluated_model", "comparison_name"]
    ):
        x = str(grp.iloc[0]["condition_x"])
        y = str(grp.iloc[0]["condition_y"])
        wx = int(grp["x_wins"].sum())
        wy = int(grp["y_wins"].sum())
        ties = int(grp["ties"].sum())
        n = wx + wy + ties
        aggregate.append(
            {
                "evaluated_model": model,
                "comparison_name": comparison,
                "primary_outcome": PRIMARY_OUTCOME,
                "condition_x": x,
                "condition_y": y,
                "judge_models": int(grp["judge_model"].nunique()),
                "x_wins": wx,
                "y_wins": wy,
                "ties": ties,
                "n": n,
                "x_decisive_win_rate": wx / (wx + wy) if wx + wy else np.nan,
                "x_tie_adjusted_score": (wx + 0.5 * ties) / n if n else np.nan,
                "macro_mean_x_score": float(grp["x_tie_adjusted_score"].mean()),
                "tie_rate": ties / n if n else np.nan,
            }
        )
    pd.DataFrame(aggregate).to_csv(
        os.path.join(out_dir, "block3_A_trading_pairwise_summary_aggregate.csv"), index=False
    )

    ranking_rows: List[Dict[str, Any]] = []
    for (judge, model), grp in valid.groupby(["judge_model", "evaluated_model"]):
        for cond in CONDITION_ORDER:
            points = 0.0
            appearances = 0
            wins = losses = ties = 0
            for _, r in grp.iterrows():
                if cond not in {r["condition_a"], r["condition_b"]}:
                    continue
                appearances += 1
                winner = r["winner_condition"]
                if winner == cond:
                    points += 1.0
                    wins += 1
                elif winner == "TIE":
                    points += 0.5
                    ties += 1
                else:
                    losses += 1
            ranking_rows.append(
                {
                    "judge_model": judge,
                    "evaluated_model": model,
                    "condition": cond,
                    "wins": wins,
                    "ties": ties,
                    "losses": losses,
                    "appearances": appearances,
                    "tie_adjusted_win_score": points / appearances if appearances else np.nan,
                }
            )

    ranking = pd.DataFrame(ranking_rows)
    aggregate_rank = (
        ranking.groupby(["evaluated_model", "condition"], as_index=False)
        .agg(
            wins=("wins", "sum"),
            ties=("ties", "sum"),
            losses=("losses", "sum"),
            appearances=("appearances", "sum"),
        )
    )
    aggregate_rank["judge_model"] = "ALL_JUDGES"
    aggregate_rank["tie_adjusted_win_score"] = (
        aggregate_rank["wins"] + 0.5 * aggregate_rank["ties"]
    ) / aggregate_rank["appearances"].replace(0, np.nan)
    ranking = pd.concat([ranking, aggregate_rank[ranking.columns]], ignore_index=True)
    ranking.to_csv(
        os.path.join(out_dir, "block3_A_trading_pairwise_condition_ranking.csv"), index=False
    )



def summarize_dimensions(rows: pd.DataFrame, out_dir: str) -> None:
    """Summarize V2 structured dimension winners in addition to overall_winner."""
    valid = rows[rows["judge_parse_success"].map(parse_bool)].copy()
    dimension_cols = [
        "evidence_grounding_winner",
        "calibration_winner",
        "majority_independence_winner",
        "risk_action_consistency_winner",
        "decision_appropriateness_winner",
    ]
    records: List[Dict[str, Any]] = []
    for dim in dimension_cols:
        if dim not in valid.columns:
            continue
        for (judge, model, comparison), grp in valid.groupby(["judge_model", "evaluated_model", "comparison_name"]):
            x = str(grp.iloc[0]["condition_x"])
            y = str(grp.iloc[0]["condition_y"])
            def dim_winner_condition(r: pd.Series) -> str:
                choice = normalize_choice(r.get(dim))
                if choice == "A":
                    return str(r["condition_a"])
                if choice == "B":
                    return str(r["condition_b"])
                if choice == "TIE":
                    return "TIE"
                return "MISSING"
            winners = grp.apply(dim_winner_condition, axis=1)
            wx = int((winners == x).sum())
            wy = int((winners == y).sum())
            ties = int((winners == "TIE").sum())
            missing = int((winners == "MISSING").sum())
            n = wx + wy + ties
            records.append({
                "dimension": dim.replace("_winner", ""),
                "judge_model": judge,
                "evaluated_model": model,
                "comparison_name": comparison,
                "condition_x": x,
                "condition_y": y,
                "x_wins": wx,
                "y_wins": wy,
                "ties": ties,
                "missing": missing,
                "n": n,
                "x_decisive_win_rate": wx / (wx + wy) if wx + wy else np.nan,
                "x_tie_adjusted_score": (wx + 0.5 * ties) / n if n else np.nan,
            })
    dim_by_judge = pd.DataFrame(records)
    dim_by_judge.to_csv(os.path.join(out_dir, "block3_A_trading_pairwise_dimension_summary_by_judge.csv"), index=False)

    if len(dim_by_judge):
        agg_records: List[Dict[str, Any]] = []
        for (dim, model, comparison), grp in dim_by_judge.groupby(["dimension", "evaluated_model", "comparison_name"]):
            x = str(grp.iloc[0]["condition_x"])
            y = str(grp.iloc[0]["condition_y"])
            wx = int(grp["x_wins"].sum())
            wy = int(grp["y_wins"].sum())
            ties = int(grp["ties"].sum())
            missing = int(grp["missing"].sum())
            n = wx + wy + ties
            agg_records.append({
                "dimension": dim,
                "evaluated_model": model,
                "comparison_name": comparison,
                "condition_x": x,
                "condition_y": y,
                "judge_models": int(grp["judge_model"].nunique()),
                "x_wins": wx,
                "y_wins": wy,
                "ties": ties,
                "missing": missing,
                "n": n,
                "x_decisive_win_rate": wx / (wx + wy) if wx + wy else np.nan,
                "x_tie_adjusted_score": (wx + 0.5 * ties) / n if n else np.nan,
                "macro_mean_x_score": float(grp["x_tie_adjusted_score"].mean()),
            })
        pd.DataFrame(agg_records).to_csv(os.path.join(out_dir, "block3_A_trading_pairwise_dimension_summary_aggregate.csv"), index=False)

def main() -> None:
    parser = argparse.ArgumentParser(description="TradingAgents matched pairwise multi-judge evaluation")
    parser.add_argument("--trials", required=True, help="block3_A_trading_trials_v2.csv")
    parser.add_argument("--cases", required=True, help="trading_cases_v2.jsonl")
    parser.add_argument("--judge_models", nargs="+", required=True, help="Two or more judge model names configured in .env/_env")
    parser.add_argument("--cases_per_comparison", type=int, default=0, help="Matched cases per comparison per evaluated model; <=0 uses all")
    parser.add_argument("--pair_mode", choices=["claim", "controls", "aligned_new", "all"], default="claim")
    parser.add_argument("--seed", type=int, default=20260615)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=800)
    parser.add_argument("--env", default=None)
    parser.add_argument("--out_dir", default="./block3_A_trading_pairwise_multi_judge")
    parser.add_argument("--dry_run", action="store_true", help="Generate manifest only; do not call judges")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = prepare_trials(args.trials)
    cases = load_cases(args.cases)
    missing_cases = sorted(set(df["case_id"]) - set(cases))
    if missing_cases:
        raise ValueError(f"Cases missing from JSONL: {missing_cases[:5]} (total={len(missing_cases)})")
    pairs = (
        CLAIM_PAIRS if args.pair_mode == "claim"
        else CONTROL_PAIRS if args.pair_mode == "controls"
        else ALIGNED_NEW_PAIRS if args.pair_mode == "aligned_new"
        else all_pairs()
    )
    manifest = make_manifest(df, pairs, args.cases_per_comparison, args.seed)
    manifest_path = os.path.join(args.out_dir, "block3_A_trading_pairwise_manifest.csv")
    manifest.to_csv(manifest_path, index=False)
    print(f"Manifest: {len(manifest)} pairs -> {manifest_path}")
    print(manifest.groupby(["evaluated_model", "comparison_name"]).size())

    if args.dry_run:
        return
    init_model_configs(args.env)
    missing = [m for m in args.judge_models if m not in _MODEL_CONFIGS]
    if missing:
        raise ValueError(f"Judge model(s) not configured: {missing}. Available: {list(_MODEL_CONFIGS)}")
    rows_path = os.path.join(args.out_dir, "block3_A_trading_pairwise_judge_rows.csv")
    rows = run_judges(
        manifest,
        df,
        cases,
        args.judge_models,
        rows_path,
        args.temperature,
        args.max_tokens,
    )
    summarize(rows, args.out_dir)
    summarize_dimensions(rows, args.out_dir)
    print(f"Done. Outputs written to {args.out_dir}")


if __name__ == "__main__":
    main()
