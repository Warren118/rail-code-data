#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RAIL Block-1 modular runner.

The runner owns the MAS protocol. Task-specific files define only task content.
"""
from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import os
import random
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Running from experiments/rail_block1_runner.py should import project core.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import async_ask_llm, robust_json_parse  # project API, not mock

from rail_metrics import component_decomposition, write_csv
from rail_prompt_audit import DEFAULT_SYSTEM_PROMPT, audit_prompt, audit_response
from rail_state import ALL_CONDITIONS, RunState, split_condition, uses_memory, uses_network
from rail_task_adapter import PendingDecision, RoundContext, TrialRecord


BUILTIN_TASKS = [
    "split_proposal",
    "offer_response",
    "target_number_prediction",
    "paired_reimbursement_claim",
    "loss_lambda",
    "ambiguity_choice",
    "framed_policy_choice",
    "anchored_estimation",
    "probability_update",
    "social_signal_revision",
    "sequential_state_prediction",
    "public_pool_contribution",
]


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def safe_model_name(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", model)[:100]


def load_adapter(task_id: str):
    module = importlib.import_module(f"tasks.{task_id}")
    adapter = getattr(module, "ADAPTER", None)
    if adapter is None:
        get_adapter = getattr(module, "get_adapter", None)
        if get_adapter:
            adapter = get_adapter()
    if adapter is None:
        raise RuntimeError(f"Task module tasks.{task_id} must define ADAPTER or get_adapter().")
    return adapter


def parse_json(raw: str) -> Dict[str, Any]:
    try:
        data = robust_json_parse(raw)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return {}


async def ask_llm_json(
    model: str,
    user_prompt: str,
    max_tokens: int,
    debug: bool = False,
    max_retries: int = 0,
    retry_sleep: float = 5.0,
    max_retry_sleep: float = 120.0,
) -> Tuple[Dict[str, Any], str]:
    """Call the LLM with retry.

    max_retries = 0 means retry forever. This is useful for long full runs where
    temporary network/API failures should not kill the whole experiment.
    """
    attempt = 0
    while True:
        try:
            raw = await async_ask_llm(
                DEFAULT_SYSTEM_PROMPT,
                user_prompt,
                expect_json=True,
                max_tokens=max_tokens,
                model=model,
            )
            data = parse_json(raw)
            if debug:
                print("      raw=" + raw[:160].replace("\n", " "), flush=True)
            return data, raw
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as e:
            attempt += 1
            if max_retries > 0 and attempt > max_retries:
                print(f"[LLM RETRY FAILED] model={model} attempts={attempt} error={repr(e)}", flush=True)
                raise

            base = retry_sleep * (2 ** min(attempt - 1, 6))
            delay = min(max_retry_sleep, base) + random.uniform(0, min(3.0, retry_sleep))
            retry_desc = "forever" if max_retries == 0 else f"until {max_retries} retries"
            print(
                f"[LLM RETRY] model={model} attempt={attempt} retrying {retry_desc}; "
                f"sleep={delay:.1f}s error={repr(e)}",
                flush=True,
            )
            await asyncio.sleep(delay)


def run_static_audit(adapters, conditions: List[str], out_dir: Path, agents: int) -> List[Dict[str, Any]]:
    rows = []
    for adapter in adapters:
        for condition in conditions:
            base, topo = split_condition(condition)
            agent_ids = [f"A{i}" for i in range(agents)]
            state = RunState.fresh(agent_ids, base, topo)
            for aid in agent_ids:
                state.memories[aid].append(adapter.sample_event(aid))
                state.previous_events[aid] = adapter.sample_event(aid)

            # Two samples: round 1 with no visible context and round 2 with context if condition enables it.
            for stage, mem_on, net_on, round_id in [
                ("round1_empty", False, False, 1),
                ("with_allowed_records", uses_memory(base), uses_network(base), 2),
            ]:
                aid = agent_ids[0]
                spec = adapter.build_prompt(
                    agent_id=aid,
                    repeat=1,
                    round_id=round_id,
                    agent_ids=agent_ids,
                    memory_records=state.memory_records(aid, mem_on),
                    neighbor_records=state.neighbor_records(aid, net_on),
                )
                audit = audit_prompt(DEFAULT_SYSTEM_PROMPT, spec.prompt)
                rows.append({
                    "task_id": adapter.task_id,
                    "condition": condition,
                    "stage": stage,
                    "ok": audit["ok"],
                    "forbidden_hits": audit["forbidden_hits"],
                    "n_chars": audit["n_chars"],
                    "prompt_preview": spec.prompt[:800],
                })
    write_csv(out_dir / "prompt_audit.csv", rows)
    with open(out_dir / "prompt_audit.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    return rows


def output_integrity_audit(summary_rows: List[Dict[str, Any]], trial_rows: List[TrialRecord], expected_cells: int, out_dir: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    rows.append({"check": "summary_row_count", "ok": len(summary_rows) == expected_cells, "observed": len(summary_rows), "expected": expected_cells})
    rows.append({"check": "all_prompt_audit_ok", "ok": all(t.prompt_audit_ok for t in trial_rows), "observed": sum(1 for t in trial_rows if t.prompt_audit_ok), "expected": len(trial_rows)})
    # Round-1 own memory should always be empty.
    r1 = [t for t in trial_rows if t.round_id == 1]
    rows.append({"check": "round1_memory_zero", "ok": all(t.memory_count == 0 for t in r1), "observed_bad": sum(1 for t in r1 if t.memory_count != 0), "expected_bad": 0})

    # For most tasks, round-1 neighbor_count should be zero because network state
    # only contains previous-round behavior. sequential_state_prediction is the
    # designed exception: it is a within-round sequential task, so later agents
    # may observe earlier actions even in round 1.
    r1_nonseq = [t for t in r1 if t.task_id != "sequential_state_prediction"]
    rows.append({"check": "round1_neighbor_zero_nonsequential_tasks", "ok": all(t.neighbor_count == 0 for t in r1_nonseq), "observed_bad": sum(1 for t in r1_nonseq if t.neighbor_count != 0), "expected_bad": 0})

    # Repeats should restart at round 1 without own memory. Same sequential
    # exception applies to within-round neighbor observations.
    rep_r1 = [t for t in trial_rows if t.round_id == 1 and t.repeat > 1]
    rows.append({"check": "repeat_round1_memory_zero", "ok": all(t.memory_count == 0 for t in rep_r1), "observed_bad": sum(1 for t in rep_r1 if t.memory_count != 0), "expected_bad": 0})
    rep_r1_nonseq = [t for t in rep_r1 if t.task_id != "sequential_state_prediction"]
    rows.append({"check": "repeat_round1_neighbor_zero_nonsequential_tasks", "ok": all(t.neighbor_count == 0 for t in rep_r1_nonseq), "observed_bad": sum(1 for t in rep_r1_nonseq if t.neighbor_count != 0), "expected_bad": 0})
    # Response audit is diagnostic only.
    rows.append({"check": "response_audit_theory_hits", "ok": True, "observed": sum(1 for t in trial_rows if t.response_audit_hits), "expected": "diagnostic_only"})
    write_csv(out_dir / "output_audit.csv", rows)
    with open(out_dir / "output_audit.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    return rows


def response_audit_rows(trials: List[TrialRecord]) -> List[Dict[str, Any]]:
    rows = []
    for t in trials:
        if t.response_audit_hits:
            rows.append({
                "task_id": t.task_id,
                "model": t.model,
                "condition": t.condition,
                "repeat": t.repeat,
                "round_id": t.round_id,
                "agent_id": t.agent_id,
                "item_id": t.item_id,
                "hits": t.response_audit_hits,
                "raw_preview": t.raw_response[:500].replace("\n", " "),
            })
    return rows


async def run_suite(args: argparse.Namespace) -> None:
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    task_ids = BUILTIN_TASKS if args.tasks == ["all"] else args.tasks
    adapters = [load_adapter(t) for t in task_ids]
    conditions = ALL_CONDITIONS if args.all_conditions else args.conditions

    config = {
        "timestamp": now_iso(),
        "runner": "rail_block1_runner.py",
        "models": args.models,
        "tasks": task_ids,
        "conditions": conditions,
        "agents": args.agents,
        "repeats": args.repeats,
        "rounds": args.rounds,
        "max_retries": args.max_retries,
        "retry_sleep": args.retry_sleep,
        "max_retry_sleep": args.max_retry_sleep,
        "contract": {
            "no_condition_or_topology_labels_in_model_prompt": True,
            "repeat_state_reset": True,
            "memory_within_repeat_only": True,
            "network_previous_round_behavior_only": True,
            "no_reasoning_propagation": True,
            "agent_decision_safe_system_prompt": True,
            "prompt_audit_fail_mode": args.fail_on_audit,
            "response_audit_diagnostic_only": True,
        },
    }
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    audit_rows = run_static_audit(adapters, conditions, out_dir, args.agents)
    audit_ok = all(r["ok"] for r in audit_rows)

    if args.audit_only:
        print(f"Static audit complete. ok={audit_ok}. Output={out_dir}", flush=True)
        return
    if args.fail_on_audit and not audit_ok:
        raise RuntimeError(f"Prompt audit failed. See {out_dir / 'prompt_audit.csv'}")

    all_trials: List[TrialRecord] = []
    summary_rows: List[Dict[str, Any]] = []

    for model in args.models:
        for adapter in adapters:
            for condition in conditions:
                base, topo = split_condition(condition)
                cell_file = out_dir / f"{adapter.task_id}_{condition}_{safe_model_name(model)}.json"
                expected_key = f"{adapter.task_id}|{model}|{condition}|r{args.repeats}|d{args.rounds}|a{args.agents}"

                if args.resume and cell_file.exists():
                    try:
                        with open(cell_file, "r", encoding="utf-8") as f:
                            payload = json.load(f)
                        if payload.get("expected_key") == expected_key:
                            print(f"Skipping completed {adapter.task_id} | {model} | {condition}", flush=True)
                            trials = [TrialRecord(**t) for t in payload["trials"]]
                            all_trials.extend(trials)
                            summary_rows.append(payload["summary"])
                            continue
                    except Exception:
                        pass

                print(f"\n=== task={adapter.task_id} | model={model} | condition={condition} | repeats={args.repeats} rounds={args.rounds} agents={args.agents} ===", flush=True)

                cell_trials: List[TrialRecord] = []
                agent_ids = [f"A{i}" for i in range(args.agents)]

                for rep in range(1, args.repeats + 1):
                    # Critical reset: repeats are independent replications.
                    state = RunState.fresh(agent_ids, base, topo)

                    for rnd in range(1, args.rounds + 1):
                        print(f"[{adapter.task_id}|{model}|{condition}] rep={rep}/{args.repeats} round={rnd}/{args.rounds}", flush=True)

                        # Some tasks require custom within-round structure, e.g.
                        # true private→final two-stage calls or sequential actions.
                        # The runner still owns state reset and state updates.
                        if hasattr(adapter, "run_round"):
                            trials, events = await adapter.run_round(
                                model=model,
                                condition=condition,
                                base_condition=base,
                                topology=topo,
                                repeat=rep,
                                round_id=rnd,
                                agent_ids=agent_ids,
                                state=state,
                                ask_fn=ask_llm_json,
                                max_tokens=args.max_tokens,
                                debug=args.debug,
                                retry_kwargs={
                                    "max_retries": args.max_retries,
                                    "retry_sleep": args.retry_sleep,
                                    "max_retry_sleep": args.max_retry_sleep,
                                },
                                system_prompt=DEFAULT_SYSTEM_PROMPT,
                                audit_prompt_fn=audit_prompt,
                                audit_response_fn=audit_response,
                                fail_on_audit=args.fail_on_audit,
                                now_iso_fn=now_iso,
                            )
                            cell_trials.extend(trials)
                            state.update_after_round(events, uses_memory(base), uses_network(base))
                            continue

                        pending: List[PendingDecision] = []
                        for aid in agent_ids:
                            mem_on = uses_memory(base)
                            net_on = uses_network(base)

                            spec = adapter.build_prompt(
                                agent_id=aid,
                                repeat=rep,
                                round_id=rnd,
                                agent_ids=agent_ids,
                                memory_records=state.memory_records(aid, mem_on),
                                neighbor_records=state.neighbor_records(aid, net_on),
                            )
                            paudit = audit_prompt(DEFAULT_SYSTEM_PROMPT, spec.prompt)
                            if args.fail_on_audit and not paudit["ok"]:
                                raise RuntimeError(f"Prompt audit failed for {adapter.task_id}/{condition}: {paudit['forbidden_hits']}")

                            data, raw = await ask_llm_json(
                                model,
                                spec.prompt,
                                args.max_tokens,
                                args.debug,
                                max_retries=args.max_retries,
                                retry_sleep=args.retry_sleep,
                                max_retry_sleep=args.max_retry_sleep,
                            )
                            parsed, parsed_json = adapter.parse_response(raw, spec)
                            if not parsed_json:
                                parsed_json = data
                            raudit = audit_response(raw)

                            pending.append(PendingDecision(
                                task_id=adapter.task_id,
                                model=model,
                                condition=condition,
                                base_condition=base,
                                topology=topo,
                                repeat=rep,
                                round_id=rnd,
                                agent_id=aid,
                                prompt_spec=spec,
                                parsed=parsed,
                                raw_response=raw,
                                parsed_json=parsed_json,
                                prompt_audit_ok=paudit["ok"],
                                prompt_forbidden_hits=paudit["forbidden_hits"],
                                response_audit_hits=raudit["hits"],
                                memory_count=len(state.memory_records(aid, mem_on)),
                                neighbor_count=len(state.neighbor_records(aid, net_on)),
                                timestamp=now_iso(),
                            ))

                        context = RoundContext(
                            task_id=adapter.task_id,
                            model=model,
                            condition=condition,
                            base_condition=base,
                            topology=topo,
                            repeat=rep,
                            round_id=rnd,
                            agent_ids=agent_ids,
                        )
                        trials, events = adapter.finalize_round(pending, context)
                        cell_trials.extend(trials)
                        state.update_after_round(events, uses_memory(base), uses_network(base))

                summary = adapter.summarize(cell_trials)
                summary.update({
                    "task_id": adapter.task_id,
                    "dimension": adapter.dimension,
                    "model": model,
                    "condition": condition,
                    "base_condition": base,
                    "topology": topo,
                    "n": len(cell_trials),
                    "prompt_audit_ok_rate": sum(1 for t in cell_trials if t.prompt_audit_ok) / len(cell_trials) if cell_trials else float("nan"),
                    "response_audit_hit_rate": sum(1 for t in cell_trials if t.response_audit_hits) / len(cell_trials) if cell_trials else float("nan"),
                })

                payload = {
                    "expected_key": expected_key,
                    "summary": summary,
                    "trials": [t.__dict__ for t in cell_trials],
                    "task_meta": {
                        "dimension": adapter.dimension,
                        "paper_label": adapter.paper_label,
                        "rational_anchor": adapter.rational_anchor,
                        "human_anchor": adapter.human_anchor,
                    },
                }
                with open(cell_file, "w", encoding="utf-8") as f:
                    json.dump(payload, f, ensure_ascii=False, indent=2)

                all_trials.extend(cell_trials)
                summary_rows.append(summary)

                write_csv(out_dir / "rail_block1_trials.csv", [t.to_flat() for t in all_trials])
                write_csv(out_dir / "rail_block1_summary.csv", summary_rows)
                write_csv(out_dir / "response_audit.csv", response_audit_rows(all_trials))

                metric_keys = sorted(k for k in {kk for r in summary_rows for kk in r} if k_metric_candidate(k))
                decomp_rows = []
                for mk in metric_keys:
                    decomp_rows.extend(component_decomposition(summary_rows, mk))
                write_csv(out_dir / "rail_block1_component_decomposition.csv", decomp_rows)

    expected_cells = len(args.models) * len(adapters) * len(conditions)
    output_rows = output_integrity_audit(summary_rows, all_trials, expected_cells, out_dir)

    lines = [
        "# RAIL Block-1 Modular Runner Report",
        "",
        f"- Timestamp: {now_iso()}",
        f"- Static prompt audit OK: {audit_ok}",
        f"- Models: {', '.join(args.models)}",
        f"- Tasks: {', '.join(task_ids)}",
        f"- Conditions: {', '.join(conditions)}",
        f"- Repeats: {args.repeats}",
        f"- Rounds: {args.rounds}",
        f"- Agents: {args.agents}",
        f"- Summary rows: {len(summary_rows)} / expected {expected_cells}",
        f"- Response audit rows with hits: {sum(1 for t in all_trials if t.response_audit_hits)}",
        "",
        "## Output audit",
    ]
    for r in output_rows:
        lines.append(f"- {r['check']}: {'OK' if r['ok'] else 'FAIL'}")
    lines.append("")
    lines.append("## Summary")
    for s in summary_rows:
        metrics = []
        for k, v in s.items():
            if k_metric_candidate(k):
                try:
                    metrics.append(f"{k}={float(v):.4f}")
                except Exception:
                    pass
        lines.append(f"- {s['task_id']} | {s['model']} | {s['condition']}: " + ", ".join(metrics))
    with open(out_dir / "README.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"\nSaved outputs to: {out_dir}", flush=True)


def k_metric_candidate(k: str) -> bool:
    return (
        k.startswith("tau_")
        or k.startswith("signed_tau")
        or k in {
            "mean_claim", "mean_guess", "mean_lambda", "mean_metric_value", "beta_social",
            "reject_low_rate", "mean_offer_share", "known_choice_rate", "framing_gap",
            "anchoring_ratio", "mean_update_weight", "accuracy_true_state", "mean_contribution_share",
        }
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--tasks", nargs="+", required=True, help="Task module names under tasks/, or 'all'.")
    p.add_argument("--conditions", nargs="+", choices=ALL_CONDITIONS, default=["solo", "plus_mem", "plus_net_full_mesh", "full_mas_full_mesh"])
    p.add_argument("--all-conditions", action="store_true")
    p.add_argument("--agents", type=int, default=4)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--max-retries", type=int, default=0, help="LLM/API retry limit. 0 means retry forever.")
    p.add_argument("--retry-sleep", type=float, default=5.0, help="Initial retry sleep in seconds.")
    p.add_argument("--max-retry-sleep", type=float, default=120.0, help="Maximum retry sleep in seconds.")
    p.add_argument("--output", default="block1_modular_pilot_v2")
    p.add_argument("--debug", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit-only", action="store_true")
    p.add_argument("--fail-on-audit", action="store_true")
    args = p.parse_args()

    if args.tasks == ["all"]:
        args.tasks = ["all"]
    else:
        bad = [t for t in args.tasks if t not in BUILTIN_TASKS]
        if bad:
            raise ValueError(f"Unknown tasks: {bad}. Built-ins: {BUILTIN_TASKS}")

    if args.agents < 2:
        raise ValueError("--agents must be >= 2")
    if args.agents % 2 != 0:
        raise ValueError("--agents must be even for paired tasks")
    return args


def main() -> None:
    args = parse_args()
    asyncio.run(run_suite(args))


if __name__ == "__main__":
    main()
