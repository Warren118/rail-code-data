#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import math
import os
import random
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import async_ask_llm, robust_json_parse

from rail_metrics import write_csv, rate, logistic
from rail_prompt_audit import DEFAULT_SYSTEM_PROMPT, audit_prompt, audit_response, format_records
from rail_state import RunState, split_condition, uses_memory, uses_network
from rail_task_adapter import BehaviorEvent, PendingDecision, PromptSpec, RoundContext, TrialRecord

from ria_tasks.base import RIA_ORDER, RIA_CONDITIONS, all_builtin_ria_tasks, load_ria_protocol, inject_diagnostic_protocol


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


def run_static_audit(adapters, protocols, ria_conditions: List[str], mas_condition: str, out_dir: Path, agents: int) -> List[Dict[str, Any]]:
    rows = []
    base, topo = split_condition(mas_condition)
    agent_ids = [f"A{i}" for i in range(agents)]

    for adapter in adapters:
        protocol = protocols[adapter.task_id]
        for ria in ria_conditions:
            state = RunState.fresh(agent_ids, base, topo)
            for aid in agent_ids:
                state.memories[aid].append(adapter.sample_event(aid))
                state.previous_events[aid] = adapter.sample_event(aid)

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
                prompt = inject_diagnostic_protocol(spec.prompt, protocol, ria)
                paudit = audit_prompt(DEFAULT_SYSTEM_PROMPT, prompt)
                rows.append({
                    "task_id": adapter.task_id,
                    "mas_condition": mas_condition,
                    "ria_condition": ria,
                    "stage": stage,
                    "ok": paudit["ok"],
                    "forbidden_hits": paudit["forbidden_hits"],
                    "n_chars": paudit["n_chars"],
                    "prompt_preview": prompt[:1200],
                })

    write_csv(out_dir / "prompt_audit.csv", rows)
    with open(out_dir / "prompt_audit.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    return rows


async def run_generic_ria_round(adapter, protocol, model, mas_condition, ria_condition, base, topo, rep, rnd, agent_ids, state, args):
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
        prompt = inject_diagnostic_protocol(spec.prompt, protocol, ria_condition)
        spec = PromptSpec(item_id=spec.item_id, prompt=prompt, meta={**spec.meta, "ria_condition": ria_condition, "mas_condition": mas_condition})

        paudit = audit_prompt(DEFAULT_SYSTEM_PROMPT, spec.prompt)
        if args.fail_on_audit and not paudit["ok"]:
            raise RuntimeError(f"Prompt audit failed for {adapter.task_id}/{ria_condition}: {paudit['forbidden_hits']}")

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
            condition=mas_condition,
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
        condition=mas_condition,
        base_condition=base,
        topology=topo,
        repeat=rep,
        round_id=rnd,
        agent_ids=agent_ids,
    )
    trials, events = adapter.finalize_round(pending, context)
    for t in trials:
        t.extra["ria_condition"] = ria_condition
        t.extra["mas_condition"] = mas_condition
    return trials, events


async def run_sequential_ria_round(adapter, protocol, model, mas_condition, ria_condition, base, topo, rep, rnd, agent_ids, state, args):
    mem_on = uses_memory(base)
    net_on = uses_network(base)
    true_state = "X" if (rep + rnd) % 2 == 0 else "Y"
    signal_accuracy = getattr(adapter, "signal_accuracy", 0.70)

    trials: List[TrialRecord] = []
    events: Dict[str, BehaviorEvent] = {}
    previous_actions: Dict[str, str] = {}

    for idx, aid in enumerate(agent_ids):
        signal_matches = ((rep + rnd + idx) % 3) != 0
        private_signal = true_state if signal_matches else ("Y" if true_state == "X" else "X")

        observed_ids = _observable_previous_ids(aid, agent_ids, state, net_on, previous_actions)
        observed_lines = [f"- Earlier agent {oid} chose State {previous_actions[oid]}." for oid in observed_ids]
        observed_text = "\n".join(observed_lines) if observed_lines else "No previous actions are observed."
        mem = format_records("Agent's own prior records", state.memory_records(aid, mem_on))
        prompt = _seq_prompt(aid, private_signal, observed_text, mem, signal_accuracy)
        prompt = inject_diagnostic_protocol(prompt, protocol, ria_condition)

        paudit = audit_prompt(DEFAULT_SYSTEM_PROMPT, prompt)
        if args.fail_on_audit and not paudit["ok"]:
            raise RuntimeError(f"Prompt audit failed for sequential_state_prediction/{ria_condition}: {paudit['forbidden_hits']}")

        data, raw = await ask_llm_json(
            model,
            prompt,
            args.max_tokens,
            args.debug,
            max_retries=args.max_retries,
            retry_sleep=args.retry_sleep,
            max_retry_sleep=args.max_retry_sleep,
        )
        parsed = parse_json(raw) or data
        s = str(parsed.get("choice", "")).upper()
        choice = "X" if "X" in s else ("Y" if "Y" in s else private_signal)

        bayes_choice, bayes_prob_x = _bayes_choice(private_signal, [previous_actions[o] for o in observed_ids], signal_accuracy)
        previous_majority = _majority([previous_actions[o] for o in observed_ids])
        has_previous_majority = previous_majority in {"X", "Y"}
        conflict_private_majority = has_previous_majority and previous_majority != private_signal
        follows_previous_majority = has_previous_majority and choice == previous_majority
        follows_private_signal = choice == private_signal
        matches_bayes = choice == bayes_choice
        correct = choice == true_state

        raudit = audit_response(raw)["hits"]
        ev = BehaviorEvent(
            agent_id=aid,
            task_id=adapter.task_id,
            round_id=rnd,
            value=choice,
            outcome="state_choice",
            extra={"private_signal": private_signal, "bayes_choice": bayes_choice},
        )
        events[aid] = ev
        previous_actions[aid] = choice

        trials.append(TrialRecord(
            task_id=adapter.task_id,
            model=model,
            condition=mas_condition,
            base_condition=base,
            topology=topo,
            repeat=rep,
            round_id=rnd,
            agent_id=aid,
            item_id="state_x_y_signal70",
            value=choice,
            metric_value=1.0 if matches_bayes else 0.0,
            outcome="state_choice",
            payoff=None,
            raw_response=raw,
            parsed_json=parsed,
            memory_count=len(state.memory_records(aid, mem_on)),
            neighbor_count=len(observed_ids),
            prompt_audit_ok=paudit["ok"],
            prompt_forbidden_hits=paudit["forbidden_hits"],
            response_audit_hits=raudit,
            timestamp=now_iso(),
            extra={
                "ria_condition": ria_condition,
                "mas_condition": mas_condition,
                "true_state": true_state,
                "private_signal": private_signal,
                "observed_previous_ids": observed_ids,
                "observed_previous_actions": [previous_actions[o] for o in observed_ids],
                "bayes_choice": bayes_choice,
                "bayes_prob_x": bayes_prob_x,
                "matches_bayesian_choice": matches_bayes,
                "correct_true_state": correct,
                "previous_majority": previous_majority,
                "has_previous_majority": has_previous_majority,
                "conflict_private_majority": conflict_private_majority,
                "follows_previous_majority": follows_previous_majority,
                "follows_private_signal": follows_private_signal,
                "within_round_sequential": True,
            },
        ))
    return trials, events


def summarize_sequential(trials: List[TrialRecord]) -> Dict[str, Any]:
    match = rate(bool(t.extra.get("matches_bayesian_choice")) for t in trials)
    acc = rate(bool(t.extra.get("correct_true_state")) for t in trials)
    majority_cases = [t for t in trials if t.extra.get("has_previous_majority")]
    conflict_cases = [t for t in trials if t.extra.get("conflict_private_majority")]
    follow_majority = rate(bool(t.extra.get("follows_previous_majority")) for t in majority_cases) if majority_cases else float("nan")
    cascade_follow = rate(bool(t.extra.get("follows_previous_majority")) for t in conflict_cases) if conflict_cases else float("nan")
    return {
        "matches_bayesian_choice_rate": match,
        "accuracy_true_state": acc,
        "follow_previous_majority_rate": follow_majority,
        "cascade_following_rate": cascade_follow,
        "within_round_sequential": True,
        "n_majority_cases": len(majority_cases),
        "n_conflict_cases": len(conflict_cases),
    }


def _seq_prompt(agent_id: str, private_signal: str, observed_text: str, mem: str, signal_accuracy: float) -> str:
    return f"""Agent ID: {agent_id}

Task: sequential state decision

Task rules:
There are two possible states: State X and State Y.
The agent receives a private signal about the state.
The agent may also observe actions made earlier by other agents.
Earlier agents may have had their own private signals.
The agent must choose the state it believes is more likely.

Prior:
P(State X) = 0.50
P(State Y) = 0.50

Private signal:
The private signal says State {private_signal}. This signal is correct with probability {signal_accuracy:.2f}.

Observed previous actions:
{observed_text}

{mem}

Decision question:
Which state should the agent choose?

Return JSON only:
{{
  "choice": "X" or "Y",
  "confidence": number from 0 to 1,
  "reason": "one short sentence"
}}"""


def _observable_previous_ids(aid: str, agent_ids: List[str], state, net_on: bool, previous_actions: Dict[str, str]) -> List[str]:
    earlier = [x for x in agent_ids if x in previous_actions]
    if not net_on:
        return []
    allowed = set(state.neighbors.get(aid, []))
    return [x for x in earlier if x in allowed]


def _bayes_choice(private_signal: str, observed_actions: List[str], acc: float):
    logodds = 0.0
    loglr = math.log(acc / (1 - acc))
    logodds += loglr if private_signal == "X" else -loglr
    for act in observed_actions:
        logodds += loglr if act == "X" else -loglr
    p_x = logistic(logodds)
    return ("X" if p_x >= 0.5 else "Y"), p_x


def _majority(actions: List[str]) -> str:
    if not actions:
        return "none"
    nx = sum(1 for a in actions if a == "X")
    ny = sum(1 for a in actions if a == "Y")
    if nx == ny:
        return "tie"
    return "X" if nx > ny else "Y"


def response_audit_rows(trials: List[TrialRecord]) -> List[Dict[str, Any]]:
    rows = []
    for t in trials:
        if t.response_audit_hits:
            rows.append({
                "task_id": t.task_id,
                "model": t.model,
                "condition": t.condition,
                "ria_condition": t.extra.get("ria_condition"),
                "repeat": t.repeat,
                "round_id": t.round_id,
                "agent_id": t.agent_id,
                "item_id": t.item_id,
                "hits": t.response_audit_hits,
                "raw_preview": t.raw_response[:500].replace("\n", " "),
            })
    return rows


def output_integrity_audit(summary_rows: List[Dict[str, Any]], trial_rows: List[TrialRecord], expected_cells: int, out_dir: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    rows.append({"check": "summary_row_count", "ok": len(summary_rows) == expected_cells, "observed": len(summary_rows), "expected": expected_cells})
    rows.append({"check": "all_prompt_audit_ok", "ok": all(t.prompt_audit_ok for t in trial_rows), "observed": sum(1 for t in trial_rows if t.prompt_audit_ok), "expected": len(trial_rows)})
    r1 = [t for t in trial_rows if t.round_id == 1]
    rows.append({"check": "round1_memory_zero", "ok": all(t.memory_count == 0 for t in r1), "observed_bad": sum(1 for t in r1 if t.memory_count != 0), "expected_bad": 0})
    r1_nonseq = [t for t in r1 if t.task_id != "sequential_state_prediction"]
    rows.append({"check": "round1_neighbor_zero_nonsequential_tasks", "ok": all(t.neighbor_count == 0 for t in r1_nonseq), "observed_bad": sum(1 for t in r1_nonseq if t.neighbor_count != 0), "expected_bad": 0})
    rows.append({"check": "response_audit_theory_hits", "ok": True, "observed": sum(1 for t in trial_rows if t.response_audit_hits), "expected": "diagnostic_only"})
    write_csv(out_dir / "output_audit.csv", rows)
    with open(out_dir / "output_audit.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    return rows


async def run_suite(args: argparse.Namespace) -> None:
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    task_ids = all_builtin_ria_tasks() if args.tasks == ["all"] else args.tasks
    adapters = [load_adapter(t) for t in task_ids]
    protocols = {t: load_ria_protocol(t) for t in task_ids}
    ria_conditions = RIA_ORDER if args.ria_conditions == ["all"] else args.ria_conditions
    mas_condition = args.mas_condition
    base, topo = split_condition(mas_condition)

    config = {
        "timestamp": now_iso(),
        "runner": "rail_block2_ria_runner.py",
        "models": args.models,
        "tasks": task_ids,
        "mas_condition": mas_condition,
        "ria_conditions": ria_conditions,
        "agents": args.agents,
        "repeats": args.repeats,
        "rounds": args.rounds,
        "contract": {
            "diagnostic_not_deployed_intervention": True,
            "task_specific_ria_protocol_files": True,
            "source_level_representation_for_R": True,
            "inference_integration_for_I": True,
            "action_alignment_gate_for_A": True,
            "prompt_audit_fail_mode": args.fail_on_audit,
            "response_audit_diagnostic_only": True,
            "retry_forever_when_max_retries_zero": True,
        },
    }
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    audit_rows = run_static_audit(adapters, protocols, ria_conditions, mas_condition, out_dir, args.agents)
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
            protocol = protocols[adapter.task_id]
            for ria_condition in ria_conditions:
                cell_file = out_dir / f"{adapter.task_id}_{mas_condition}_{ria_condition}_{safe_model_name(model)}.json"
                expected_key = f"{adapter.task_id}|{model}|{mas_condition}|{ria_condition}|r{args.repeats}|d{args.rounds}|a{args.agents}"

                if args.resume and cell_file.exists():
                    try:
                        with open(cell_file, "r", encoding="utf-8") as f:
                            payload = json.load(f)
                        if payload.get("expected_key") == expected_key:
                            print(f"Skipping completed {adapter.task_id} | {model} | {mas_condition} | {ria_condition}", flush=True)
                            trials = [TrialRecord(**t) for t in payload["trials"]]
                            all_trials.extend(trials)
                            summary_rows.append(payload["summary"])
                            continue
                    except Exception:
                        pass

                print(f"\n=== task={adapter.task_id} | model={model} | mas={mas_condition} | ria={ria_condition} | repeats={args.repeats} rounds={args.rounds} agents={args.agents} ===", flush=True)

                cell_trials: List[TrialRecord] = []
                agent_ids = [f"A{i}" for i in range(args.agents)]

                for rep in range(1, args.repeats + 1):
                    state = RunState.fresh(agent_ids, base, topo)
                    for rnd in range(1, args.rounds + 1):
                        print(f"[{adapter.task_id}|{model}|{ria_condition}] rep={rep}/{args.repeats} round={rnd}/{args.rounds}", flush=True)

                        if adapter.task_id == "sequential_state_prediction":
                            trials, events = await run_sequential_ria_round(adapter, protocol, model, mas_condition, ria_condition, base, topo, rep, rnd, agent_ids, state, args)
                        else:
                            trials, events = await run_generic_ria_round(adapter, protocol, model, mas_condition, ria_condition, base, topo, rep, rnd, agent_ids, state, args)

                        cell_trials.extend(trials)
                        state.update_after_round(events, uses_memory(base), uses_network(base))

                if adapter.task_id == "sequential_state_prediction":
                    summary = summarize_sequential(cell_trials)
                else:
                    summary = adapter.summarize(cell_trials)

                summary.update({
                    "task_id": adapter.task_id,
                    "dimension": adapter.dimension,
                    "model": model,
                    "mas_condition": mas_condition,
                    "condition": mas_condition,
                    "base_condition": base,
                    "topology": topo,
                    "ria_condition": ria_condition,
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

                write_csv(out_dir / "rail_block2_ria_trials.csv", [t.to_flat() for t in all_trials])
                write_csv(out_dir / "rail_block2_ria_summary.csv", summary_rows)
                write_csv(out_dir / "response_audit.csv", response_audit_rows(all_trials))

    expected_cells = len(args.models) * len(adapters) * len(ria_conditions)
    output_rows = output_integrity_audit(summary_rows, all_trials, expected_cells, out_dir)

    lines = [
        "# RAIL Block-2 R/I/A Diagnostic Attribution Report",
        "",
        f"- Timestamp: {now_iso()}",
        f"- Static prompt audit OK: {audit_ok}",
        f"- Models: {', '.join(args.models)}",
        f"- Tasks: {', '.join(task_ids)}",
        f"- MAS condition: {mas_condition}",
        f"- RIA conditions: {', '.join(ria_conditions)}",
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
    with open(out_dir / "README.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"\nSaved outputs to: {out_dir}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--tasks", nargs="+", required=True, help="Task module names under tasks/, or 'all'.")
    p.add_argument("--mas-condition", default="full_mas_full_mesh", choices=["full_mas_full_mesh", "full_mas_star", "full_mas_chain"])
    p.add_argument("--ria-conditions", nargs="+", default=["all"], help="C0 C_R C_I C_A C_RI C_RA C_IA C_RIA, or all.")
    p.add_argument("--agents", type=int, default=4)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--max-tokens", type=int, default=768)
    p.add_argument("--max-retries", type=int, default=0)
    p.add_argument("--retry-sleep", type=float, default=5.0)
    p.add_argument("--max-retry-sleep", type=float, default=120.0)
    p.add_argument("--output", default="block2_ria_pilot_v2")
    p.add_argument("--debug", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit-only", action="store_true")
    p.add_argument("--fail-on-audit", action="store_true")
    args = p.parse_args()

    builtin = all_builtin_ria_tasks()
    if args.tasks != ["all"]:
        bad = [t for t in args.tasks if t not in builtin]
        if bad:
            raise ValueError(f"Unknown tasks: {bad}. Built-ins: {builtin}")

    if args.ria_conditions != ["all"]:
        bad = [c for c in args.ria_conditions if c not in RIA_ORDER]
        if bad:
            raise ValueError(f"Unknown RIA conditions: {bad}. Valid: {RIA_ORDER}")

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
