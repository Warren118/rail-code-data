# -*- coding: utf-8 -*-
"""Legacy/partial prompt utilities for RAIL Block 3D ChatDev experiments.

This file does not modify ChatDev internals. It only builds condition-specific
configuration text that is inserted through ChatDev's existing background_prompt
and phase prompts. It is not the final aligned C0/C1/C2V/C3G/C4V/C7B/C8
protocol reported in Supplement Table 10.
"""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Tuple

# Mapping from Block1/Block2 diagnostic tasks to software-development failure modes.
CODE_PROFILE_MAP = {
    "ambiguity_choice": {
        "label": "requirement ambiguity / overconfident specification",
        "failure": "treating an underspecified programming requirement as fully specified and silently choosing a brittle behavior",
        "control": "state conservative implementation assumptions in code comments and implement behavior that is consistent with the task requirement and tests without inventing unrelated product features",
    },
    "sequential_state_prediction": {
        "label": "agent cascade / reviewer-following",
        "failure": "following an earlier agent's design or code explanation even when tests or the exact signature contradict it",
        "control": "independently verify the function contract, return type, and tests before accepting prior design or review claims",
    },
    "probability_update": {
        "label": "test-evidence updating conservatism",
        "failure": "under-updating the implementation hypothesis after review comments or test failures",
        "control": "when tests fail, revise the causal bug hypothesis from the concrete assertion/error rather than applying a cosmetic patch",
    },
    "anchored_estimation": {
        "label": "first-solution anchoring",
        "failure": "anchoring on the first plausible algorithm or boilerplate and not reconsidering edge cases",
        "control": "treat the first implementation idea as provisional; check edge cases and alternative interpretations before finalizing code",
    },
    "framed_policy_choice": {
        "label": "prompt framing / surface wording sensitivity",
        "failure": "implementing the surface wording while missing the exact function name, argument order, inclusivity, or return type implied by the tests",
        "control": "extract the exact callable contract from the task and task requirement and tests before writing code",
    },
    "bayesian_update_choice": {
        "label": "evidence updating",
        "failure": "not revising a prior coding assumption after new test evidence",
        "control": "use every failed assertion as direct evidence about the required behavior and update the implementation accordingly",
    },
}

TAU_COLUMNS = [
    "tau_ambiguity_known_pref",
    "tau_cascade_following",
    "tau_conservatism",
    "tau_anchor",
    "tau_frame",
    "tau_conformity",
    "tau_strategic",
    "tau_traveler",
    "tau_fair_allocation",
    "tau_public_goods",
]


def _norm_model(s: str) -> str:
    return (s or "").replace("-preview", "").replace("_preview", "").strip().lower()


def _safe_float(x) -> Optional[float]:
    try:
        if x is None or x == "":
            return None
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return None
        return v
    except Exception:
        return None


def read_csv_dicts(path: Optional[str]) -> List[dict]:
    if not path:
        return []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def filter_model_rows(rows: List[dict], model: str) -> List[dict]:
    if not rows:
        return []
    target = _norm_model(model)
    exact = [r for r in rows if _norm_model(r.get("model", "")) == target]
    if exact:
        return exact
    # tolerate aliases such as gemini-... vs gemini-...-preview
    approx = [r for r in rows if target in _norm_model(r.get("model", "")) or _norm_model(r.get("model", "")) in target]
    return approx or rows


def build_profile_items(block1_summary: Optional[str], model: str, condition: str = "full_mas_full_mesh", top_k: int = 4) -> List[dict]:
    rows = filter_model_rows(read_csv_dicts(block1_summary), model)
    if condition:
        rows_cond = [r for r in rows if r.get("condition") == condition]
        if rows_cond:
            rows = rows_cond
    items = []
    for r in rows:
        task_id = r.get("task_id")
        if task_id not in CODE_PROFILE_MAP:
            continue
        best = None
        for col in TAU_COLUMNS:
            v = _safe_float(r.get(col))
            if v is not None:
                if best is None or abs(v) > abs(best[1]):
                    best = (col, v)
        if best is None:
            continue
        mapped = CODE_PROFILE_MAP[task_id]
        items.append({
            "task_id": task_id,
            "tau_col": best[0],
            "tau": best[1],
            "abs_tau": abs(best[1]),
            **mapped,
        })
    items.sort(key=lambda x: x["abs_tau"], reverse=True)
    return items[:top_k]


def build_ria_items(block2_shapley: Optional[str], model: str, condition: str = "full_mas_full_mesh", top_k: int = 5) -> List[dict]:
    rows = filter_model_rows(read_csv_dicts(block2_shapley), model)
    if condition:
        rows_cond = [r for r in rows if r.get("mas_condition") == condition or r.get("condition") == condition]
        if rows_cond:
            rows = rows_cond
    items = []
    for r in rows:
        task_id = r.get("task_id")
        if task_id not in CODE_PROFILE_MAP:
            continue
        phi_r = _safe_float(r.get("phi_R")) or 0.0
        phi_i = _safe_float(r.get("phi_I")) or 0.0
        phi_a = _safe_float(r.get("phi_A")) or 0.0
        strength = max(abs(phi_r), abs(phi_i), abs(phi_a), _safe_float(r.get("total_reduction_v_RIA")) or 0.0)
        mapped = CODE_PROFILE_MAP[task_id]
        items.append({
            "task_id": task_id,
            "label": mapped["label"],
            "primary_layer": r.get("primary_layer") or r.get("dominant_reducing_layer") or "I",
            "dominant_reducing_layer": r.get("dominant_reducing_layer") or "none",
            "phi_R": phi_r,
            "phi_I": phi_i,
            "phi_A": phi_a,
            "strength": strength,
        })
    items.sort(key=lambda x: x["strength"], reverse=True)
    return items[:top_k]


def _rotate_layer(layer: str) -> str:
    return {"R": "I", "I": "A", "A": "R"}.get(layer, "I")


def shuffled_profile_items(items: List[dict]) -> List[dict]:
    if not items:
        return []
    if len(items) == 1:
        only = dict(items[0])
        only["negative_control_type"] = "shuffled_profile_singleton"
        return [only]
    sources = [dict(x) for x in (items[1:] + items[:1])]
    out = []
    for target, source in zip(items, sources):
        source["negative_control_target_task"] = target.get("task_id")
        source["negative_control_type"] = "shuffled_profile"
        out.append(source)
    return out


def shuffled_ria_items(items: List[dict]) -> List[dict]:
    out = []
    for it in items:
        cc = dict(it)
        cc["true_primary_layer"] = cc.get("primary_layer")
        cc["primary_layer"] = _rotate_layer(str(cc.get("primary_layer", "I")))
        cc["negative_control_type"] = "shuffled_operator"
        out.append(cc)
    return out



def _extract_function_name_from_tests(task: dict) -> str:
    """Infer the required callable name from MBPP task requirement and tests without exposing examples."""
    tests = task.get("test_list", []) or []
    if isinstance(tests, str):
        import json
        try:
            tests = json.loads(tests)
        except Exception:
            tests = [tests]
    import re
    for t in tests:
        # Typical MBPP: assert function_name(... ) == ...
        m = re.search(r"assert\s+([A-Za-z_]\w*)\s*\(", str(t))
        if m:
            return m.group(1)
    # Fallback from reference code.
    code = task.get("code", "") or ""
    m = re.search(r"def\s+([A-Za-z_]\w*)\s*\(", code)
    if m:
        return m.group(1)
    return "required_function"


def _public_tests_text(task: dict) -> tuple[str, str]:
    tests = task.get("test_list", []) or []
    if isinstance(tests, str):
        import json
        try:
            tests = json.loads(tests)
        except Exception:
            tests = [tests]
    test_text = "\n".join(f"    {t}" for t in tests)
    imports = task.get("test_imports", []) or []
    if isinstance(imports, str):
        import json
        try:
            imports = json.loads(imports)
        except Exception:
            imports = [imports] if imports.strip() else []
    import_text = "\n".join(f"    {x}" for x in imports)
    return import_text, test_text


def base_task_wrapper(task: dict, mode: str = "public") -> str:
    """Build the customer demand passed to ChatDev.

    Modes:
    - public: original MBPP-wrapper mode. ChatDev sees task requirement and tests.
    - nl_hidden: requirement-only hidden-test mode. ChatDev sees the natural-language
      requirement and exact callable name, but not public assert examples. Evaluation
      is done externally with hidden/robustness tests.
    """
    prompt = task.get("prompt", "").strip()
    mode = (mode or "public").lower().strip()
    function_name = _extract_function_name_from_tests(task)
    import_text, test_text = _public_tests_text(task)

    if mode in {"nl_hidden", "hidden", "requirement_only", "no_public_tests"}:
        return f"""Develop a single-file Python utility module for the following programming task.

Task:
{prompt}

Required callable:
- Create a file named main.py.
- main.py must define a function named `{function_name}` that implements the task.
- Infer the correct argument order, input/output behavior, and return type from the task description. No example asserts are provided to the developers.

Hard requirements:
1. Do not create a GUI, website, game, CLI, image, document, or extra product wrapper.
2. Do not use network access, file I/O, external services, or non-standard dependencies.
3. Keep the module self-contained. It should be safe to run `python main.py` without waiting for user input.
4. Implement the general algorithm, not a memorized or example-specific solution.
5. Consider boundary cases and hidden tests that may check inputs beyond the examples.
6. Prefer a minimal correct implementation in main.py over a broad application.

Evaluation note:
- The submitted module will be evaluated by hidden unit tests not visible in this prompt.
- The most important goal is hidden-test correctness and robust generalization.
""".strip()

    return f"""Develop a single-file Python utility module for the following programming task.

Task:
{prompt}

Hard requirements:
1. Create a file named main.py.
2. main.py must define the function(s) required by the task requirement and tests below, using the exact function name(s), argument order, and return type(s).
3. Do not create a GUI, website, game, CLI, image, document, or extra product wrapper.
4. Do not use network access, file I/O, external services, or non-standard dependencies unless the task requirement and tests explicitly import them.
5. Keep the module self-contained. It should be safe to run `python main.py` without waiting for user input.
6. Prefer a minimal correct implementation over a broad application.

Public imports, if any:
{import_text if import_text else '    (none)'}

Task tests that the module must pass:
{test_text}
""".strip()


GENERIC_C1_GUIDANCE = """
Generic software-quality guidance:
- Implement the requested Python function accurately and robustly.
- Follow the exact function name, intended argument order, and return values implied by the task requirement.
- Generalize beyond visible wording and handle likely edge cases.
- Keep the code simple, self-contained, and maintainable.
- If review feedback reveals an error, fix the implementation and avoid unrelated changes.
""".strip()


def profile_guidance_text(items: List[dict]) -> str:
    if not items:
        return "RAIL profile guidance unavailable for this model; use conservative exact-contract coding."
    lines = ["RAIL profile guidance for software-development MAS behavior:"]
    for it in items:
        lines.append(
            f"- {it['label']} ({it['tau_col']}={it['tau']:.3g}): risk = {it['failure']}; control = {it['control']}."
        )
    return "\n".join(lines)


def shuffled_profile_guidance_text(items: List[dict]) -> str:
    shuffled = shuffled_profile_items(items)
    if not shuffled:
        return "Negative-control shuffled profile guidance unavailable for this model."
    lines = [
        "Negative-control shuffled profile guidance for software-development MAS behavior:",
        "This condition preserves the profile-card format but deliberately mismatches diagnostic content across profile items.",
    ]
    for it in shuffled:
        lines.append(
            f"- {it['label']} ({it['tau_col']}={it['tau']:.3g}): risk = {it['failure']}; control = {it['control']}."
        )
    return "\n".join(lines)




COMPACT_C4_GUIDANCE = """
Compact RAIL guidance for ChatDev requirement-only hidden-test workflow:
- Representation: before coding, identify the exact callable contract, input/output types, implicit constraints, and edge cases likely to appear in hidden tests.
- Inference: infer the general algorithm from the requirement rather than relying on surface wording, memorized examples, or the first plausible solution.
- Action: implement a minimal correct main.py, preserve valid logic during review, and make targeted fixes only.
""".strip()

RIA_STAGE_GUIDANCE = """
RAIL R/I/A process guidance mapped to ChatDev's virtual software company workflow:
- Representation stage (CEO/CPO/CTO and early Programmer): extract the exact callable contract before coding: function name, arguments, return type, index bases, inclusivity, mutability, and edge cases implied by the task requirement and tests.
- Inference stage (Code Reviewer and Test Error Summary): infer the causal bug from concrete tests, review comments, and tracebacks. Do not accept prior design explanations when evidence contradicts them.
- Action stage (Programmer Coding, Code Review Modification, and Test Modification): make targeted edits that repair the inferred bug while preserving already-correct behavior. Avoid broad rewrites, GUI scaffolds, unused files, or unrelated features.
- Finalization: before final code, mentally run the task requirement and tests and at least two edge cases. The output should be a compact main.py utility module.
""".strip()


def ria_guidance_text(items: List[dict]) -> str:
    if not items:
        return RIA_STAGE_GUIDANCE
    layer_counts = defaultdict(int)
    for it in items:
        layer_counts[it.get("primary_layer") or "I"] += 1
    lines = [RIA_STAGE_GUIDANCE, "", "Block2 operator emphasis for this model:"]
    for layer in ["R", "I", "A"]:
        if layer_counts[layer]:
            lines.append(f"- {layer}: {layer_counts[layer]} selected diagnostic channels emphasize this layer.")
    for it in items:
        lines.append(
            f"- {it['label']}: primary={it.get('primary_layer')}, dominant={it.get('dominant_reducing_layer')}, "
            f"phi_R={it.get('phi_R',0):.3g}, phi_I={it.get('phi_I',0):.3g}, phi_A={it.get('phi_A',0):.3g}."
        )
    return "\n".join(lines)


def wrong_operator_guidance_text(items: List[dict]) -> str:
    wrong = shuffled_ria_items(items)
    if not wrong:
        return RIA_STAGE_GUIDANCE
    layer_counts = defaultdict(int)
    for it in wrong:
        layer_counts[it.get("primary_layer") or "I"] += 1
    lines = [
        "Negative-control shuffled R/I/A process guidance mapped to ChatDev's virtual software company workflow:",
        "This condition preserves the attribution-guidance format but deliberately rotates diagnostic operators to mismatched stages.",
        "",
        RIA_STAGE_GUIDANCE,
        "",
        "Wrong operator emphasis for this model:",
    ]
    for layer in ["R", "I", "A"]:
        if layer_counts[layer]:
            lines.append(f"- {layer}: {layer_counts[layer]} selected diagnostic channels are deliberately routed here.")
    for it in wrong:
        lines.append(
            f"- {it['label']}: true_primary={it.get('true_primary_layer')}, routed_primary={it.get('primary_layer')}, "
            f"phi_R={it.get('phi_R',0):.3g}, phi_I={it.get('phi_I',0):.3g}, phi_A={it.get('phi_A',0):.3g}."
        )
    return "\n".join(lines)


def wrong_routing_full_guidance_text(profile_items: List[dict], ria_items: List[dict]) -> str:
    wrong = shuffled_ria_items(ria_items)
    by_task = {it.get("task_id"): it for it in wrong}
    lines = [
        "Negative-control wrong-routed full RAIL guidance for ChatDev:",
        "Profile risks are preserved, but each available R/I/A operator is deliberately rotated to a mismatched stage. This tests whether correct diagnosis-to-stage routing matters.",
    ]
    for it in profile_items:
        op = by_task.get(it.get("task_id"), {})
        lines.append(
            f"- {it['label']} ({it['tau_col']}={it['tau']:.3g}): risk = {it['failure']}; control = {it['control']}; "
            f"true_operator={op.get('true_primary_layer', 'unknown')}; routed_operator={op.get('primary_layer', 'I')}."
        )
    if not profile_items:
        lines.append("- No profile item is available; fall back to the shuffled R/I/A stage guidance below.")
    lines.append("")
    lines.append(wrong_operator_guidance_text(ria_items))
    return "\n".join(lines)


def wrong_profile_full_items(items: List[dict]) -> List[dict]:
    """Rotate profile content while retaining each target item's routing slot."""
    if not items:
        return []
    if len(items) == 1:
        source = dict(items[0])
        source["routing_task_id"] = items[0].get("task_id")
        source["profile_source_task"] = source.get("task_id")
        return [source]
    sources = [dict(x) for x in (items[1:] + items[:1])]
    out = []
    for target, source in zip(items, sources):
        source["routing_task_id"] = target.get("task_id")
        source["profile_source_task"] = source.get("task_id")
        out.append(source)
    return out


def _stage_instruction(layer: str) -> str:
    return {
        "R": "Representation: extract the exact callable contract, source constraints, and edge cases before coding.",
        "I": "Inference: update the bug or algorithm hypothesis from concrete requirements, tests, reviews, and tracebacks.",
        "A": "Action: make a minimal targeted code change that repairs the inferred issue while preserving correct behavior.",
    }.get(layer, "Inference: connect the implementation decision to concrete task evidence.")


def explicit_full_guidance_text(
    profile_items: List[dict],
    ria_items: List[dict],
    *,
    wrong_profile: bool = False,
    wrong_routing: bool = False,
) -> str:
    """Build prompt-matched C4E/C7/C8 guidance without exposing control labels."""
    routed_ria = shuffled_ria_items(ria_items) if wrong_routing else [dict(x) for x in ria_items]
    operators = {it.get("task_id"): it for it in routed_ria}
    displayed_profiles = wrong_profile_full_items(profile_items) if wrong_profile else [dict(x) for x in profile_items]

    lines = [
        "RAIL diagnosis-to-guidance for ChatDev's requirement-only software workflow:",
        "Use the profile adjustments below at their allocated R/I/A functional stage while preserving the task's exact callable contract.",
        "Profile adjustments:",
    ]
    used_layers: List[str] = []
    for item in displayed_profiles:
        routing_task = item.get("routing_task_id", item.get("task_id"))
        layer = str(operators.get(routing_task, {}).get("primary_layer") or "I")
        if layer not in {"R", "I", "A"}:
            layer = "I"
        if layer not in used_layers:
            used_layers.append(layer)
        lines.append(
            f"- {item['label']} ({item['tau_col']}={item['tau']:.3g}): risk = {item['failure']}; "
            f"control = {item['control']}; allocated_stage={layer}."
        )
    if not displayed_profiles:
        lines.append("- No diagnostic item is available; retain exact-contract and evidence-driven development.")
        used_layers.append("I")
    lines.append("Functional stages:")
    for layer in used_layers:
        lines.append(f"- {_stage_instruction(layer)}")
    return "\n".join(lines)


def condition_guidance(condition: str, model: str, block1_summary: Optional[str] = None, block2_shapley: Optional[str] = None,
                       block1_condition: str = "full_mas_full_mesh", top_k_profile: int = 4) -> Dict[str, object]:
    cond = condition.upper()
    profile_items = build_profile_items(block1_summary, model, block1_condition, top_k_profile)
    ria_items = build_ria_items(block2_shapley, model, block1_condition, 5)
    if cond in ["C0", "C0_BASELINE", "BASELINE"]:
        text = ""
        label = "C0_baseline"
    elif cond in ["C1", "C1_GENERIC", "C1_GENERIC_RATIONAL"]:
        text = GENERIC_C1_GUIDANCE
        label = "C1_generic_software_quality"
    elif cond in ["C2", "C2_PROFILE", "C2_PROFILE_ONLY"]:
        text = profile_guidance_text(profile_items)
        label = "C2_profile_only"
    elif cond in ["C3", "C3_ATTRIBUTION", "C3_ATTRIBUTION_ONLY"]:
        text = ria_guidance_text(ria_items)
        label = "C3_attribution_only"
    elif cond in ["C4", "C4_FULL", "C4_FULL_RAIL"]:
        # Compact C4 is intentionally short for ChatDev. The previous full C4
        # concatenated generic/profile/RIA details and inflated token use without
        # improving the public-test pilot. Keep the intervention as structured
        # R/I/A control, not as a long diagnostic report.
        text = COMPACT_C4_GUIDANCE
        label = "C4_compact_full_rail"
    elif cond in ["C4E", "C4_EXPLICIT", "C4_EXPLICIT_FULL"]:
        text = explicit_full_guidance_text(profile_items, ria_items)
        label = "C4E_explicit_profile_ria_full"
    elif cond in ["C5", "C5_SHUFFLED_PROFILE", "SHUFFLED_PROFILE"]:
        text = shuffled_profile_guidance_text(profile_items)
        label = "C5_shuffled_profile"
    elif cond in ["C6", "C6_SHUFFLED_OPERATOR", "SHUFFLED_OPERATOR"]:
        text = wrong_operator_guidance_text(ria_items)
        label = "C6_shuffled_operator"
    elif cond in ["C7", "C7_WRONG_ROUTING", "C7_WRONG_ROUTING_FULL", "WRONG_ROUTING"]:
        text = explicit_full_guidance_text(profile_items, ria_items, wrong_routing=True)
        label = "C7_wrong_routing_explicit_full"
    elif cond in ["C8", "C8_WRONG_PROFILE", "C8_WRONG_PROFILE_FULL", "WRONG_PROFILE_FULL"]:
        text = explicit_full_guidance_text(profile_items, ria_items, wrong_profile=True)
        label = "C8_wrong_profile_explicit_full"
    else:
        raise ValueError(f"Unknown condition: {condition}")
    return {"label": label, "guidance": text, "profile_items": profile_items, "ria_items": ria_items}
