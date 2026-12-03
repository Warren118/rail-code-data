# ChatDev Legacy / Partial Wrapper

This directory contains an earlier partial execution wrapper and does **not**
generate the final aligned ChatDev protocol reported in Supplement Table 10.
It is retained to document the authors' integration boundary with a
ChatDev-style workflow, not as an end-to-end reproduction entry point for the
final application results.

## Final submitted protocol

The final aligned validation uses conditions `C0`, `C1`, `C2V`, `C3G`, `C4V`,
`C7B`, and `C8`, with 50 attempted tasks per model--condition. Its submitted
evidence is deliberately frozen and structured:

- `data/applications/chatdev_manifest.json`: configuration and model contract;
- `data/applications/chatdev_validation_protocol.json`: condition meanings and
  comparison rule;
- `data/applications/chatdev_hidden_eval_rows.csv`: sanitized task-level hidden
  outcomes;
- `data/applications/chatdev_hidden_comparisons.csv`: final matched contrasts;
- `scripts/verify_application_results.py`: verification of the primary table
  and structured-input audit.

For GPT, comparisons involving one failed workflow use the 49 tasks available
in both conditions. This matched-case rule is recorded in the structured
outcomes and Supplement Table 10.

## Boundary of this wrapper

The scripts in this directory use earlier condition names such as `C2`, `C3`,
`C4E`, and `C7`; they are legacy/partial implementation material, not aliases
for the final aligned protocol. They require a separately obtained ChatDev
installation, proprietary model credentials, and benchmark data. The archive
does not redistribute MBPP/EvalPlus prompts, reference solutions, public tests,
or hidden tests. Accordingly, the final protocol is auditable from its released
structured records but is not represented as a fully rerunnable third-party
workflow in this submission archive.

If independently working with lawfully obtained benchmark data, the helper
`make_mbpp_subset.py` can generate a local task subset from the pre-specified
task identifiers in `data/task_subsets.json`. Do not add third-party benchmark
content to this archive.
