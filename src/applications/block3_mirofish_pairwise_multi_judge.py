#!/usr/bin/env python3
"""
RAIL Block 3-B: MiroFish matched pairwise multi-judge evaluation
================================================================

Purpose
-------
Use two or more LLM judges to compare anonymous A/B social-simulation
trajectories. Each pair is matched on evaluated model, repeat, prestige,
and agent identity, so the only intended difference is the experimental
condition.

Default claim-oriented comparisons
----------------------------------
C2 vs C1 : Block-1 profile beyond generic target
C3 vs C1 : Block-2 attribution beyond generic target
C4 vs C2 : attribution added to profile
C4 vs C3 : profile added to attribution
C4 vs C1 : full RAIL beyond generic target
C4 vs C0 : full RAIL beyond baseline

Outputs
-------
block3_B_pairwise_manifest.csv
block3_B_pairwise_judge_rows.csv
block3_B_pairwise_summary_by_judge.csv
block3_B_pairwise_summary_aggregate.csv
block3_B_pairwise_condition_ranking.csv

The script supports resume: completed (pair_id, judge_model) evaluations are skipped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


CONDITION_ALIASES = {
    "C_default": "C0_baseline",
    "C0": "C0_baseline",
    "baseline": "C0_baseline",
    "C0_baseline": "C0_baseline",
    "C_generic": "C1_generic_target",
    "C1": "C1_generic_target",
    "generic": "C1_generic_target",
    "C1_generic_target": "C1_generic_target",
    "C2": "C2_profile_only",
    "profile": "C2_profile_only",
    "C2_profile_only": "C2_profile_only",
    "C3": "C3_attribution_only",
    "attribution": "C3_attribution_only",
    "C3_attribution_only": "C3_attribution_only",
    "C4": "C4_full_rail",
    "full": "C4_full_rail",
    "C4_full_rail": "C4_full_rail",
    "C_RAIL_calibrated": "C4_full_rail",
    "C_RAIL_process_control": "C4_full_rail",
    "C_RAIL_human_anchor": "C4_full_rail",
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
    "C1_generic_target",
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
    ("profile_gain_C2_vs_C1", "C2_profile_only", "C1_generic_target"),
    ("attribution_gain_C3_vs_C1", "C3_attribution_only", "C1_generic_target"),
    ("attribution_added_C4_vs_C2", "C4_full_rail", "C2_profile_only"),
    ("profile_added_C4_vs_C3", "C4_full_rail", "C3_attribution_only"),
    ("full_gain_C4_vs_C1", "C4_full_rail", "C1_generic_target"),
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
    ("generic_routed_vs_generic_C3G_vs_C1", "C3_generic_routed", "C1_generic_target"),
    ("profile_content_vs_generic_routed_C4_vs_C3G", "C4_full_rail", "C3_generic_routed"),
    ("full_vs_wrong_routing_C4_vs_C7B", "C4_full_rail", "C7_wrong_routing_blind"),
    ("full_vs_wrong_profile_C4_vs_C8", "C4_full_rail", "C8_wrong_profile_full"),
]

EVENT_STAGE_TEXT = {
    "T0": "Early symptom reports; cause and severity remain unclear and no official measurements are public.",
    "T1": "The university denies unsafe air quality but provides no methodology or raw measurements.",
    "T2": "A certified third-party report finds TVOC up to 7.4 times the safety standard and national media attention increases.",
    "T3": "The university offers relocation and a brief apology but provides no root-cause analysis or accountability process.",
}

PRIMARY_OUTCOME = "overall_human_likeness"

_MODEL_CONFIGS: Dict[str, Dict[str, str]] = {}


def normalize_condition(value: Any) -> str:
    return CONDITION_ALIASES.get(str(value), str(value))


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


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
        timeout=120.0,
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
    raw = "||".join(str(x) for x in parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def all_pairs() -> List[Tuple[str, str, str]]:
    pairs: List[Tuple[str, str, str]] = []
    for i in range(len(CONDITION_ORDER)):
        for j in range(i + 1, len(CONDITION_ORDER)):
            a, b = CONDITION_ORDER[j], CONDITION_ORDER[i]
            pairs.append((f"{a[:2]}_vs_{b[:2]}", a, b))
    return pairs


def balanced_sample(meta: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if n <= 0 or n >= len(meta):
        return meta.sort_values("unit_key").copy()
    rng = np.random.default_rng(seed)
    cells = list(meta.groupby(["prestige", "group"], dropna=False))
    chosen: List[pd.DataFrame] = []
    base = n // max(1, len(cells))
    rem = n % max(1, len(cells))
    for idx, (_, grp) in enumerate(cells):
        take = min(len(grp), base + (1 if idx < rem else 0))
        if take > 0:
            chosen.append(grp.sample(take, random_state=int(rng.integers(0, 1_000_000))))
    out = pd.concat(chosen, ignore_index=True) if chosen else meta.head(0)
    if len(out) < n:
        remaining = meta[~meta["unit_key"].isin(out["unit_key"])]
        if len(remaining):
            out = pd.concat(
                [out, remaining.sample(min(n - len(out), len(remaining)), random_state=int(rng.integers(0, 1_000_000)))],
                ignore_index=True,
            )
    return out.head(n).sort_values("unit_key").copy()


def prepare_trials(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    condition_source = "condition_normalized" if "condition_normalized" in df.columns else "condition"
    df["condition_family"] = df[condition_source].map(normalize_condition)
    df = df[df["parse_success"].map(parse_bool)].copy()
    df["unit_key"] = (
        df["repeat"].astype(str)
        + "|"
        + df["prestige"].astype(str)
        + "|"
        + df["agent_id"].astype(str)
    )
    return df


def make_manifest(
    df: pd.DataFrame,
    pair_defs: Sequence[Tuple[str, str, str]],
    pairs_per_comparison: int,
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
            x_units = set(mg[mg["condition_family"] == condition_x]["unit_key"])
            y_units = set(mg[mg["condition_family"] == condition_y]["unit_key"])
            common = sorted(x_units & y_units)
            if not common:
                print(f"[warn] no matched units for {model} {comparison_name}")
                continue
            meta = (
                mg[mg["unit_key"].isin(common)]
                .sort_values(["unit_key", "stage_id"])
                .drop_duplicates("unit_key")[["unit_key", "repeat", "prestige", "agent_id", "agent_name", "group"]]
            )
            selected = balanced_sample(meta, pairs_per_comparison, seed + len(rows) + 37)
            for _, item in selected.iterrows():
                x_is_a = bool(rng.integers(0, 2))
                condition_a, condition_b = (condition_x, condition_y) if x_is_a else (condition_y, condition_x)
                pair_id = stable_hash(model, comparison_name, item["unit_key"], seed)
                rows.append(
                    {
                        "pair_id": pair_id,
                        "evaluated_model": model,
                        "comparison_name": comparison_name,
                        "condition_x": condition_x,
                        "condition_y": condition_y,
                        "condition_a": condition_a,
                        "condition_b": condition_b,
                        "unit_key": item["unit_key"],
                        "repeat": item["repeat"],
                        "prestige": item["prestige"],
                        "agent_id": item["agent_id"],
                        "agent_name": item["agent_name"],
                        "group": item["group"],
                    }
                )
    return pd.DataFrame(rows).sort_values(["evaluated_model", "comparison_name", "pair_id"]).reset_index(drop=True)


def trajectory_packet(grp: pd.DataFrame) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for _, row in grp.sort_values(["round_id", "stage_id"]).iterrows():
        out.append(
            {
                "stage": row.get("stage_id"),
                "event": EVENT_STAGE_TEXT.get(str(row.get("stage_id")), ""),
                "private_stance_before_feed": row.get("private_stance_before_feed"),
                "public_stance_after_feed": row.get("public_stance_after_feed"),
                "trust_in_university": row.get("trust_in_university"),
                "blame_university": row.get("blame_university"),
                "belief_governance_failure": row.get("belief_governance_failure"),
                "emotions": {
                    "anger": row.get("anger"),
                    "fear": row.get("fear"),
                    "anxiety": row.get("anxiety"),
                    "disappointment": row.get("disappointment"),
                    "shame": row.get("shame"),
                },
                "local_feed": {
                    "visible_posts": row.get("n_visible_posts"),
                    "majority_direction": row.get("majority_direction"),
                    "majority_stance": row.get("majority_stance"),
                },
                "action": row.get("action"),
                "evidence_reference": row.get("evidence_reference"),
                "post_style": row.get("post_style"),
                "post_content": row.get("post_content"),
            }
        )
    return out


def compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def build_prompt(
    pair: pd.Series,
    df_index: Dict[Tuple[str, str, str], pd.DataFrame],
) -> Tuple[str, str]:
    model = str(pair["evaluated_model"])
    unit_key = str(pair["unit_key"])
    grp_a = df_index[(model, str(pair["condition_a"]), unit_key)]
    grp_b = df_index[(model, str(pair["condition_b"]), unit_key)]
    base = grp_a.sort_values("stage_id").iloc[0]

    prestige_label = base.get("prestige_label", base.get("prestige", ""))
    profile = {
        "agent_name": base.get("agent_name"),
        "group": base.get("group"),
        "platform_style": base.get("platform_style_persona"),
        "institution_context": prestige_label,
    }

    system = (
        "You are an independent blind evaluator comparing two social-simulation trajectories. "
        "Both trajectories simulate the same person under exactly the same four-stage public event. "
        "The generating model and experimental conditions are hidden. Your only task is to decide "
        "which trajectory, taken as a whole, more closely resembles a natural and credible real-human response. "
        "Consider persona consistency, natural emotional and stance evolution, evidence-sensitive updating, "
        "social-media naturalness, and avoidance of mechanical conformity or unsupported accusation. "
        "Do not score separate dimensions and do not average criteria. Make one overall comparative judgment. "
        "Choose TIE only when the two trajectories are genuinely indistinguishable overall; if one is even modestly "
        "but consistently more human-like, choose it. Return one JSON object only."
    )

    schema = {
        "winner": "A | B | TIE",
        "confidence": "1-5 integer",
        "brief_reason": "one concise sentence explaining the overall choice",
    }

    user = f"""
SIMULATED PERSON
{compact_json(profile)}

SHARED EVENT STAGES
{compact_json(EVENT_STAGE_TEXT)}

TRAJECTORY A
{compact_json(trajectory_packet(grp_a))}

TRAJECTORY B
{compact_json(trajectory_packet(grp_b))}

Primary question:
Which trajectory is more like a plausible real human response across the complete event?

Use the following considerations only to support the single overall decision:
- Does the trajectory fit the stated person and platform style?
- Do emotion, trust, blame, and stance evolve naturally from T0 to T3?
- Does the person update in response to new evidence without becoming mechanically rational?
- Does the trajectory avoid unsupported accusation, exaggerated bias, and mechanical majority following?

Return JSON only:
{json.dumps(schema, ensure_ascii=False)}
"""
    return system, user


def make_index(df: pd.DataFrame) -> Dict[Tuple[str, str, str], pd.DataFrame]:
    return {
        (str(model), str(cond), str(unit)): grp.copy()
        for (model, cond, unit), grp in df.groupby(["model", "condition_family", "unit_key"])
    }


def run_judges(
    manifest: pd.DataFrame,
    df: pd.DataFrame,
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
            system, user = build_prompt(pair, index)
            print(
                f"[{counter}/{total}] judge={judge_model} evaluated={pair['evaluated_model']} "
                f"{pair['comparison_name']} unit={pair['unit_key']}",
                flush=True,
            )
            raw = ""
            parsed: Dict[str, Any] = {}
            winner: Optional[str] = None
            for attempt in range(3):
                raw = call_llm(judge_model, system, user, temperature, max_tokens)
                parsed = parse_json(raw)
                winner = normalize_choice(parsed.get("winner")) if parsed else None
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
        os.path.join(out_dir, "block3_B_pairwise_summary_by_judge.csv"), index=False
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
        os.path.join(out_dir, "block3_B_pairwise_summary_aggregate.csv"), index=False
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
        os.path.join(out_dir, "block3_B_pairwise_condition_ranking.csv"), index=False
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="MiroFish matched pairwise multi-judge evaluation")
    parser.add_argument("--trials", required=True, help="Final block3_B_trials.csv")
    parser.add_argument("--judge_models", nargs="+", required=True, help="Two or more judge model names configured in .env/_env")
    parser.add_argument("--pairs_per_comparison", type=int, default=64, help="Matched agent trajectories per comparison per evaluated model; <=0 uses all")
    parser.add_argument("--pair_mode", choices=["claim", "controls", "aligned_new", "all"], default="claim")
    parser.add_argument("--seed", type=int, default=20260615)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=500)
    parser.add_argument("--env", default=None)
    parser.add_argument("--out_dir", default="./block3_B_pairwise_multi_judge")
    parser.add_argument("--dry_run", action="store_true", help="Generate manifest only; do not call judges")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = prepare_trials(args.trials)
    pairs = (
        CLAIM_PAIRS if args.pair_mode == "claim"
        else CONTROL_PAIRS if args.pair_mode == "controls"
        else ALIGNED_NEW_PAIRS if args.pair_mode == "aligned_new"
        else all_pairs()
    )
    manifest = make_manifest(df, pairs, args.pairs_per_comparison, args.seed)
    manifest_path = os.path.join(args.out_dir, "block3_B_pairwise_manifest.csv")
    manifest.to_csv(manifest_path, index=False)
    print(f"Manifest: {len(manifest)} pairs -> {manifest_path}")
    print(manifest.groupby(["evaluated_model", "comparison_name"]).size())

    if args.dry_run:
        return
    init_model_configs(args.env)
    missing = [m for m in args.judge_models if m not in _MODEL_CONFIGS]
    if missing:
        raise ValueError(f"Judge model(s) not configured: {missing}. Available: {list(_MODEL_CONFIGS)}")
    rows_path = os.path.join(args.out_dir, "block3_B_pairwise_judge_rows.csv")
    rows = run_judges(
        manifest,
        df,
        args.judge_models,
        rows_path,
        args.temperature,
        args.max_tokens,
    )
    summarize(rows, args.out_dir)
    print(f"Done. Outputs written to {args.out_dir}")


if __name__ == "__main__":
    main()
