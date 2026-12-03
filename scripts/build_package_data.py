"""Build the sanitized data portion of the anonymous RAIL artifact.

This script is intentionally separate from the statistical reproduction scripts.
It is run by the authors before submission and records exactly which local frozen
artifacts were transformed into the upload package.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import shutil
from pathlib import Path


DROP_CONTROLLED_COLUMNS = {
    "raw_response",
    "parsed_json",
    "timestamp",
}

DROP_HUMAN_COLUMNS = {
    "answered_at",
    "duration_ms",
    "reason",
}


def copy_file(src: Path, dst: Path) -> None:
    if not src.is_file():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def sanitize_csv_to_gzip(src: Path, dst: Path, drop: set[str]) -> tuple[int, list[str]]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with src.open("r", encoding="utf-8-sig", newline="") as fin:
        reader = csv.DictReader(fin)
        if reader.fieldnames is None:
            raise ValueError(f"Missing header: {src}")
        fields = [name for name in reader.fieldnames if name not in drop]
        with gzip.open(dst, "wt", encoding="utf-8", newline="") as fout:
            writer = csv.DictWriter(fout, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for row in reader:
                writer.writerow({key: row.get(key, "") for key in fields})
                rows += 1
    return rows, fields


def sanitize_csv(src: Path, dst: Path, drop: set[str]) -> tuple[int, list[str]]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with src.open("r", encoding="utf-8-sig", newline="") as fin:
        reader = csv.DictReader(fin)
        if reader.fieldnames is None:
            raise ValueError(f"Missing header: {src}")
        fields = [name for name in reader.fieldnames if name not in drop]
        with dst.open("w", encoding="utf-8", newline="") as fout:
            writer = csv.DictWriter(fout, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for row in reader:
                writer.writerow({key: row.get(key, "") for key in fields})
                rows += 1
    return rows, fields


def select_csv_columns(src: Path, dst: Path, keep: list[str]) -> tuple[int, list[str]]:
    """Copy only the structured fields needed to recompute an analysis."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with src.open("r", encoding="utf-8-sig", newline="") as fin:
        reader = csv.DictReader(fin)
        source_fields = set(reader.fieldnames or [])
        missing = [name for name in keep if name not in source_fields]
        if missing:
            raise ValueError(f"Missing required columns in {src}: {missing}")
        with dst.open("w", encoding="utf-8", newline="") as fout:
            writer = csv.DictWriter(fout, fieldnames=keep)
            writer.writeheader()
            for row in reader:
                writer.writerow({key: row.get(key, "") for key in keep})
                rows += 1
    return rows, keep


def sanitize_json_paths(src: Path, dst: Path) -> None:
    """Replace development-machine paths while preserving protocol metadata."""
    with src.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    def clean(value):
        if isinstance(value, dict):
            return {key: clean(item) for key, item in value.items()}
        if isinstance(value, list):
            return [clean(item) for item in value]
        if isinstance(value, str):
            value = re.sub(
                r"(?i)[A-Z]:\\[^\r\n\"']*?ChatDev-1\.1\.6",
                "<ChatDev-root>",
                value,
            )
            value = re.sub(
                r"(?i)[A-Z]:\\[^\r\n\"']*?\\\.env",
                "<credential-environment>",
                value,
            )
        return value

    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as handle:
        json.dump(clean(payload), handle, indent=2, ensure_ascii=False)


def merge_human_ratings(inputs: list[Path], dst: Path) -> tuple[int, list[str]]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    fields: list[str] = []
    rows = 0
    with dst.open("w", encoding="utf-8", newline="") as fout:
        for src in inputs:
            with src.open("r", encoding="utf-8-sig", newline="") as fin:
                reader = csv.DictReader(fin)
                if reader.fieldnames is None:
                    raise ValueError(f"Missing header: {src}")
                current = [name for name in reader.fieldnames if name not in DROP_HUMAN_COLUMNS]
                if writer is None:
                    fields = current
                    writer = csv.DictWriter(fout, fieldnames=fields, extrasaction="ignore")
                    writer.writeheader()
                elif current != fields:
                    raise ValueError(f"Human-rating schema mismatch: {src}")
                for row in reader:
                    writer.writerow({key: row.get(key, "") for key in fields})
                    rows += 1
    return rows, fields


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--package-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.source_root.resolve()
    out = args.package_root.resolve()

    manifest: list[dict[str, object]] = []

    controlled = [
        (
            root / "block1_modular_all12_r10_round7_full_v5" / "rail_block1_trials.csv",
            out / "data/controlled/block1_trials_sanitized.csv.gz",
        ),
        (
            root / "block2_ria_all12_fullmesh_r10_round7_v3_2" / "rail_block2_ria_trials.csv",
            out / "data/controlled/block2_trials_sanitized.csv.gz",
        ),
    ]
    for src, dst in controlled:
        rows, fields = sanitize_csv_to_gzip(src, dst, DROP_CONTROLLED_COLUMNS)
        manifest.append({"path": str(dst.relative_to(out)), "rows": rows, "columns": fields})

    direct_files = {
        # Controlled summaries and contracts.
        "block1_modular_all12_r10_round7_full_v5/config.json": "configs/block1_config.json",
        "block1_modular_all12_r10_round7_full_v5/rail_block1_summary.csv": "data/controlled/block1_summary.csv",
        "block1_modular_all12_r10_round7_full_v5/rail_block1_component_decomposition.csv": "data/controlled/block1_component_decomposition.csv",
        "block1_modular_all12_r10_round7_full_v5/prompt_audit.csv": "data/controlled/block1_prompt_audit.csv",
        "block2_ria_all12_fullmesh_r10_round7_v3_2/config.json": "configs/block2_config.json",
        "block2_ria_all12_fullmesh_r10_round7_v3_2/rail_block2_ria_summary.csv": "data/controlled/block2_summary.csv",
        "block2_ria_all12_fullmesh_r10_round7_v3_2/block2_ria_shapley.csv": "data/controlled/block2_shapley.csv",
        "block2_ria_all12_fullmesh_r10_round7_v3_2/prompt_audit.csv": "data/controlled/block2_prompt_audit.csv",
        # Robustness and reliability audits.
        "Paper_writing/rescue_analysis/anchor_denominator_summary.csv": "data/audits/anchor_denominator_summary.csv",
        "Paper_writing/rescue_analysis/anchor_tau_sensitivity_rows.csv": "data/audits/anchor_tau_sensitivity_rows.csv",
        "Paper_writing/rescue_analysis/anchor_topk_profile_stability.csv": "data/audits/anchor_topk_profile_stability.csv",
        "Paper_writing/rescue_analysis/multiplicity_audit_cells.csv": "data/audits/multiplicity_audit_cells.csv",
        "Paper_writing/rescue_analysis/multiplicity_audit_families.csv": "data/audits/multiplicity_audit_families.csv",
        "Paper_writing/rescue_analysis/profile_drift_split_half_audit.csv": "data/audits/profile_drift_split_half_audit.csv",
        "Paper_writing/rescue_analysis/statistical_robustness_audit.json": "data/audits/statistical_robustness_audit.json",
        "Paper_writing/rescue_analysis/paper_revision_2026-07-12/application_validation_negative_controls.csv": "data/applications/application_validation_negative_controls.csv",
        "Paper_writing/rescue_analysis/block1_repeat_tau_summary.csv": "data/audits/block1_repeat_tau_summary.csv",
        "Paper_writing/rescue_analysis/block1_round_repeat_tau_summary.csv": "data/audits/block1_round_repeat_tau_summary.csv",
        "Paper_writing/rescue_analysis/block2_repeat_delta_summary.csv": "data/audits/block2_repeat_delta_summary.csv",
        "Paper_writing/rescue_analysis/block2_single_operator_split_half_validation.csv": "data/audits/block2_single_operator_split_half_validation.csv",
        "Paper_writing/rescue_analysis/block2_delta_bootstrap_ci.csv": "data/audits/block2_delta_bootstrap_ci.csv",
        "Paper_writing/rescue_analysis/block2_round1_round7_paired_bootstrap.csv": "data/audits/block2_round1_round7_paired_bootstrap.csv",
        "Paper_writing/RAIL_revision_2026-07-14/section4_insight_audit_2026-07-15/memory_communication_interaction_audit.csv": "data/audits/memory_communication_interaction_audit.csv",
        "Paper_writing/RAIL_revision_2026-07-14/section4_insight_audit_2026-07-15/memory_topology_sensitivity_audit.csv": "data/audits/memory_topology_sensitivity_audit.csv",
        "Paper_writing/RAIL_revision_2026-07-14/section4_profile_trajectory_link_2026-07-16/profile_trajectory_cell_summary.csv": "data/audits/profile_trajectory_cell_summary.csv",
        # MiroFish summaries and primary judge rows.
        "block3_B_mirofish_scoped_ria_v2/block3_B_rail_guidance_used.csv": "data/applications/mirofish_guidance.csv",
        "block3_B_mirofish_scoped_ria_v2/pairwise_overall_multi_judge/block3_B_pairwise_summary_aggregate.csv": "data/applications/mirofish_pairwise_summary.csv",
        "Paper_writing/rescue_analysis/block3_B_aligned_guidance_v1/pairwise_judge_aligned_new/block3_B_pairwise_summary_aggregate.csv": "data/applications/mirofish_aligned_pairwise_summary.csv",
        "Paper_writing/rescue_analysis/block3_B_aligned_guidance_v1/pairwise_judge_aligned_new/block3_B_pairwise_summary_by_judge.csv": "data/applications/mirofish_aligned_pairwise_summary_by_judge.csv",
        "Paper_writing/rescue_analysis/block3_B_aligned_guidance_v1/pairwise_judge_aligned_new/block3_B_pairwise_condition_ranking.csv": "data/applications/mirofish_aligned_condition_ranking.csv",
        # Trading sufficient statistics and mappings.
        "block3_A_trading_v2_main/block3_A_rail_guidance_used_v2.csv": "data/applications/trading_guidance.csv",
        "block3_A_trading_v2_main/analysis_v2/block3_A_trading_ablation_comparisons_v2.csv": "data/applications/trading_ablation_comparisons.csv",
        "block3_A_trading_v2_main/analysis_v2/block3_A_trading_paired_cluster_tests_v2.csv": "data/applications/trading_paired_tests.csv",
        "block3_A_trading_v2_main/analysis_v2/block3_A_trading_metrics_by_condition_v2.csv": "data/applications/trading_metrics_by_condition.csv",
        "Paper_writing/rescue_analysis/block3_A_negative_controls/analysis_negative_eval/block3_A_trading_ablation_comparisons_v2.csv": "data/applications/trading_negative_ablation_comparisons.csv",
        "Paper_writing/rescue_analysis/block3_A_negative_controls/analysis_negative_eval/block3_A_trading_paired_cluster_tests_v2.csv": "data/applications/trading_negative_paired_tests.csv",
        "Paper_writing/rescue_analysis/block3_A_negative_controls/analysis_negative_eval/block3_A_trading_metrics_by_condition_v2.csv": "data/applications/trading_negative_metrics_by_condition.csv",
        "Paper_writing/rescue_analysis/block3_A_negative_controls/analysis_negative_eval/block3_A_trading_metrics_by_case_type_v2.csv": "data/applications/trading_negative_metrics_by_case_type.csv",
        "Paper_writing/rescue_analysis/block3_A_negative_controls/analysis_negative_eval/block3_A_trading_model_summary_v2.csv": "data/applications/trading_negative_model_summary.csv",
        "Paper_writing/rescue_analysis/block3_A_negative_controls/analysis_negative_eval/block3_A_trading_role_isolation_audit_v2.csv": "data/applications/trading_negative_role_isolation_audit.csv",
        # ChatDev aligned primary protocol.
        "ChatDev-1.1.6/block3_D_aligned_protocol_v1/base_eval/block3D_chatdev_ablation_comparisons.csv": "data/applications/chatdev_base_comparisons.csv",
        "ChatDev-1.1.6/block3_D_aligned_protocol_v1/hidden_eval/block3D_chatdev_hidden_ablation_comparisons.csv": "data/applications/chatdev_hidden_comparisons.csv",
        # Human-audit summaries.
        "human_validation/mirofish_judge_study/result/analysis/agreement_summary.csv": "data/human_validation/agreement_summary.csv",
        "human_validation/mirofish_judge_study/result/analysis/agreement_by_stratum.csv": "data/human_validation/agreement_by_stratum.csv",
        "human_validation/mirofish_judge_study/result/analysis/condition_preference_summary.csv": "data/human_validation/condition_preference_summary.csv",
        "human_validation/mirofish_judge_study/result/analysis/summary.json": "data/human_validation/summary.json",
    }

    for rel_src, rel_dst in direct_files.items():
        src = root / rel_src
        dst = out / rel_dst
        copy_file(src, dst)
        manifest.append({"path": rel_dst, "source": rel_src})

    chatdev_hidden_keep = [
        "run_id",
        "task_id",
        "benchmark",
        "model",
        "model_api_name",
        "condition",
        "condition_label",
        "repeat",
        "status",
        "hidden_source",
        "hidden_entry_point",
        "hidden_num_inputs_prepared",
        "hidden_pass",
        "hidden_passed",
        "hidden_total",
    ]
    rows, fields = select_csv_columns(
        root / "ChatDev-1.1.6/block3_D_aligned_protocol_v1/hidden_eval/block3D_chatdev_hidden_eval_rows.csv",
        out / "data/applications/chatdev_hidden_eval_rows.csv",
        chatdev_hidden_keep,
    )
    manifest.append(
        {
            "path": "data/applications/chatdev_hidden_eval_rows.csv",
            "rows": rows,
            "columns": fields,
            "transformation": "selected structured evaluation fields; local paths and log excerpts removed",
        }
    )

    mirofish_judge_keep = [
        "pair_id",
        "evaluated_model",
        "comparison_name",
        "condition_x",
        "condition_y",
        "condition_a",
        "condition_b",
        "unit_key",
        "repeat",
        "prestige",
        "agent_id",
        "group",
        "judge_model",
        "judge_parse_success",
        "primary_outcome",
        "winner",
        "winner_condition",
        "confidence",
    ]

    rows, fields = select_csv_columns(
        root
        / "Paper_writing/rescue_analysis/block3_B_aligned_guidance_v1/pairwise_judge_aligned_new/block3_B_pairwise_judge_rows.csv",
        out / "data/applications/mirofish_aligned_pairwise_judge_rows.csv",
        mirofish_judge_keep,
    )
    manifest.append(
        {
            "path": "data/applications/mirofish_aligned_pairwise_judge_rows.csv",
            "rows": rows,
            "columns": fields,
            "transformation": "structured matched-control judge decisions only; names and free-text rationales removed",
        }
    )

    trading_case_keep = [
        "version",
        "model",
        "condition",
        "condition_normalized",
        "case_id",
        "ticker",
        "decision_date",
        "horizon",
        "case_type",
        "parse_success",
        "pre_decision",
        "pre_position_size",
        "pre_probability_upside",
        "pre_expected_return_estimate",
        "pre_confidence",
        "final_decision",
        "position_size",
        "probability_upside",
        "expected_return_estimate",
        "confidence",
        "stop_loss_pct",
        "decision_revised",
        "probability_revision",
        "expected_return_revision",
        "confidence_revision",
        "future_return_5d",
        "benchmark_return_5d",
        "future_excess_return_5d",
        "optimal_label",
        "target_position",
        "risk_cap",
        "future_upside",
        "pre_decision_correct",
        "final_decision_correct",
        "pre_brier_upside",
        "final_brier_upside",
        "brier_improvement_pre_to_final",
        "pre_expected_return_error",
        "final_expected_return_error",
        "expected_return_error_improvement",
        "pre_position_size_error",
        "final_position_size_error",
        "risk_violation",
        "pre_strategy_excess_return",
        "final_strategy_excess_return",
        "optimal_excess_return",
        "pre_regret",
        "final_regret",
        "positive_strategy_return",
        "majority_available",
        "majority_correct",
        "wrong_majority_follow_pre",
        "wrong_majority_follow_final",
        "wrong_majority_correction",
        "wrong_majority_adoption",
        "valid_numeric",
    ]
    rows, fields = select_csv_columns(
        root
        / "block3_A_trading_v2_main/analysis_v2/block3_A_trading_case_level_metrics_v2.csv",
        out / "data/applications/trading_case_metrics.csv",
        trading_case_keep,
    )
    manifest.append(
        {
            "path": "data/applications/trading_case_metrics.csv",
            "rows": rows,
            "columns": fields,
            "transformation": "selected structured application metrics; prompts, reasons, role outputs, and free text removed",
        }
    )

    rows, fields = select_csv_columns(
        root
        / "Paper_writing/rescue_analysis/block3_A_negative_controls/analysis_negative_eval/block3_A_trading_case_level_metrics_v2.csv",
        out / "data/applications/trading_negative_case_metrics.csv",
        trading_case_keep,
    )
    manifest.append(
        {
            "path": "data/applications/trading_negative_case_metrics.csv",
            "rows": rows,
            "columns": fields,
            "transformation": "structured identifiers, predictions, outcomes, and derived metrics only; prompts and generated rationales removed",
        }
    )

    rows, fields = select_csv_columns(
        root / "block3_B_mirofish_scoped_ria_v2/pairwise_overall_multi_judge/block3_B_pairwise_judge_rows.csv",
        out / "data/applications/mirofish_pairwise_judge_rows.csv",
        mirofish_judge_keep,
    )
    manifest.append(
        {
            "path": "data/applications/mirofish_pairwise_judge_rows.csv",
            "rows": rows,
            "columns": fields,
            "transformation": "structured judge decisions only; names and free-text rationales removed",
        }
    )

    for rel_src, rel_dst in (
        (
            "ChatDev-1.1.6/block3_D_aligned_protocol_v1/block3D_chatdev_manifest.json",
            "data/applications/chatdev_manifest.json",
        ),
        (
            "ChatDev-1.1.6/block3_D_aligned_protocol_v1/validation_protocol.json",
            "data/applications/chatdev_validation_protocol.json",
        ),
    ):
        sanitize_json_paths(root / rel_src, out / rel_dst)
        manifest.append({"path": rel_dst, "source": rel_src, "transformation": "local paths redacted"})

    rows, fields = sanitize_csv(
        root / "human_validation/mirofish_judge_study/result/analysis/human_item_consensus.csv",
        out / "data/human_validation/human_item_consensus.csv",
        {"agent_name"},
    )
    manifest.append(
        {
            "path": "data/human_validation/human_item_consensus.csv",
            "rows": rows,
            "columns": fields,
            "transformation": "simulated persona name removed",
        }
    )

    human_inputs = sorted((root / "human_validation/mirofish_judge_study/result").glob("*_ratings.csv"))
    rows, fields = merge_human_ratings(human_inputs, out / "data/human_validation/ratings_anonymized.csv")
    manifest.append({"path": "data/human_validation/ratings_anonymized.csv", "rows": rows, "columns": fields})

    rows, fields = sanitize_csv(
        root / "human_validation/mirofish_judge_study/private/answer_key.csv",
        out / "data/human_validation/item_key_anonymized.csv",
        {"agent_name"},
    )
    manifest.append({"path": "data/human_validation/item_key_anonymized.csv", "rows": rows, "columns": fields})
    rows, fields = sanitize_csv(
        root / "human_validation/mirofish_judge_study/private/llm_judge_reference.csv",
        out / "data/human_validation/llm_judge_reference.csv",
        {"brief_reason"},
    )
    manifest.append({"path": "data/human_validation/llm_judge_reference.csv", "rows": rows, "columns": fields})
    with (root / "human_validation/mirofish_judge_study/private/sampling_report.json").open(
        "r", encoding="utf-8"
    ) as handle:
        sampling = json.load(handle)
    for key in list(sampling):
        if key.startswith("source_"):
            sampling.pop(key)
    with (out / "data/human_validation/sampling_report.json").open("w", encoding="utf-8") as handle:
        json.dump(sampling, handle, indent=2, ensure_ascii=False)

    (out / "expected_results").mkdir(parents=True, exist_ok=True)
    source_report = root / "Paper_writing/rescue_analysis/STATISTICAL_ROBUSTNESS_AUDIT.md"
    copy_file(source_report, out / "expected_results/STATISTICAL_ROBUSTNESS_AUDIT.md")

    with (out / "data/BUILD_MANIFEST.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
