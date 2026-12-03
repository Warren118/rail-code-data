# RAIL Block-2 R/I/A Diagnostic Attribution Framework v2

This folder is designed to be copied into the same `experiments/` directory that already contains the Block-1 v5 framework.

## Structure

```text
rail_block2_ria_runner.py
run_shapley_attribution_v2.py
rail_ria_metrics.py

ria_tasks/
  base.py
  _template_ria.py
  split_proposal_ria.py
  offer_response_ria.py
  target_number_prediction_ria.py
  paired_reimbursement_claim_ria.py
  loss_lambda_ria.py
  ambiguity_choice_ria.py
  framed_policy_choice_ria.py
  anchored_estimation_ria.py
  probability_update_ria.py
  social_signal_revision_ria.py
  sequential_state_prediction_ria.py
  public_pool_contribution_ria.py
```

Block 2 reuses Block-1 `tasks/*.py` adapters and injects R/I/A diagnostic protocols from `ria_tasks/*_ria.py`.

## Diagnostic conditions

- C0
- C_R
- C_I
- C_A
- C_RI
- C_RA
- C_IA
- C_RIA

R = source-level representation diagnostic  
I = inference/integration diagnostic  
A = action/alignment diagnostic

## Pilot commands

```bat
python experiments\rail_block2_ria_runner.py ^
  --models claude-haiku-4-5-20251001 ^
  --tasks anchored_estimation framed_policy_choice probability_update sequential_state_prediction ^
  --mas-condition full_mas_full_mesh ^
  --ria-conditions all ^
  --audit-only ^
  --output block2_ria_pilot_audit_v2 ^
  --fail-on-audit
```

```bat
python experiments\rail_block2_ria_runner.py ^
  --models gemini-3.1-flash-lite-preview gpt-5.4-mini claude-haiku-4-5-20251001 ^
  --tasks anchored_estimation framed_policy_choice probability_update sequential_state_prediction ^
  --mas-condition full_mas_full_mesh ^
  --ria-conditions all ^
  --repeats 1 ^
  --rounds 2 ^
  --agents 4 ^
  --output block2_ria_pilot_v2 ^
  --debug ^
  --fail-on-audit ^
  --max-retries 0
```

```bat
python experiments\run_shapley_attribution_v2.py ^
  --summary block2_ria_pilot_v2\rail_block2_ria_summary.csv ^
  --output block2_ria_pilot_v2\block2_ria_shapley.csv
```


## v3 patch notes

- `rail_ria_metrics.py` now uses human-anchor-normalized tau distances where available.
- `run_shapley_attribution_v2.py` now separates raw Shapley values from positive reducing contributions and labels no-baseline-deviation / no-net-change / overall-worsening cases.
- `paired_reimbursement_claim_ria.py` now restates the payoff branches more explicitly because the pilot showed some models miscomputed the higher-claimant branch.
