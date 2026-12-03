# Data dictionary

`controlled/` contains the two frozen controlled experiments. The gzip trial
files remove raw text, JSON payloads, and timestamps but preserve every native
numeric/choice field needed to audit task aggregation. The summary files are the
direct inputs to the profile and R/I/A analyses.

`audits/` contains repeat-level sufficient statistics and complete anchor,
multiplicity, and split-repeat audit results.

`applications/` contains matched-control outcomes, application-native metrics,
and frozen diagnosis-to-guidance mappings. Large third-party market and benchmark
corpora are excluded.

`applications/application_validation_negative_controls.csv` is the source of
the primary model-stratified application estimates reported in the main paper
and Supplement Table~10. In contrast,
`applications/mirofish_aligned_pairwise_summary.csv` contains pooled descriptive
MiroFish rates and is not the repeat-equal primary estimator; its point values
therefore need not match the primary table exactly.

`human_validation/` contains 240 anonymous ratings (5 raters x 48 items), a
sanitized item key, two LLM-judge references, and the reported agreement outputs.
No timestamps, response durations, or free-text reasons are included.
