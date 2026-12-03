# Statistical Robustness Audit

## Multiplicity sensitivity

Exact two-sided sign-flip tests use the ten paired repeat-level effects. Benjamini--Hochberg correction is applied separately within four pre-specified result families at q=.05.

| Family | Tests | p<.05 | BH q<.05 | BH positive/negative |
|---|---:|---:|---:|---:|
| memory_communication_interaction | 33 | 9 | 8 | 4/4 |
| memory_topology_range_narrowing | 36 | 9 | 7 | 7/0 |
| round1_round7_drift | 108 | 26 | 19 | 6/13 |
| joint_ria_response | 36 | 14 | 14 | 12/2 |

## Disjoint-repeat reliability

- Full-sample profile-range/mean-absolute-drift Spearman rho: 0.857.
- Fixed repeats 1--5 vs 6--10 cross-half rho: 0.822 / 0.856.
- Across all 126 balanced 5/5 partitions (252 directional cross-half estimates), median rho 0.842, 95% descriptive range [0.779, 0.873], positive fraction 1.000.
- Median split-half reliability: configuration range 0.962; drift 0.923.

## Interpretation boundary

The multiplicity audit is a sensitivity analysis of the descriptive cell-level results, not a replacement for the paper's effect sizes and repeat-cluster intervals. The cross-half analysis directly separates the repeats used to estimate configuration range from those used to estimate drift, reducing the possibility that their association is produced by shared within-repeat measurement noise.