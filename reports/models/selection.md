# Stage C: champion selection on month 5

Champion: `xgboost/s2`. These are month-5 development estimates; month 5 also selects the champion.

| Finalist | Recall at 5% FPR | Pipeline steps | Latency (ms per 1,000 rows) |
|---|---:|---:|---:|
| `gradient_boosting/s1` | 0.5386 | 4 | 7.3 |
| `gradient_boosting/s2` | 0.5386 | 3 | 6.8 |
| `gradient_boosting/s3` | 0.5443 | 5 | 6.7 |
| `xgboost/s1` | 0.5408 | 4 | 7.1 |
| `xgboost/s2` | 0.5379 | 2 | 6.2 |
| `xgboost/s3` | 0.5429 | 4 | 6.8 |

Steps of the tie rule:

- Leader by recall at 5% FPR: gradient_boosting/s3 (0.5443).
- Tied with the leader (difference interval not entirely below 0): gradient_boosting/s1, gradient_boosting/s2, xgboost/s1, xgboost/s2, xgboost/s3.
- Still tied on PR-AUC: xgboost/s1, xgboost/s2, xgboost/s3.
- The simpler pipeline settles the tie: xgboost/s2.

Paired bootstrap intervals of each difference from the leader (finalist minus leader):

| Finalist | Recall difference interval | PR-AUC difference interval |
|---|---|---|
| `gradient_boosting/s1` | [-0.0206, +0.0092] | [-0.0111, -0.0004] |
| `gradient_boosting/s2` | [-0.0156, +0.0050] | [-0.0150, -0.0017] |
| `gradient_boosting/s3` | - | [-0.0275, -0.0102] |
| `xgboost/s1` | [-0.0170, +0.0120] | - |
| `xgboost/s2` | [-0.0170, +0.0064] | [-0.0091, +0.0031] |
| `xgboost/s3` | [-0.0120, +0.0128] | [-0.0090, +0.0032] |

**Reading the intervals.** The bootstrap intervals are an operational device of the pre-registered selection rule, not independent statistical inference: the leader is chosen on the same month-5 rows that the intervals are computed on, and no correction for multiple comparisons is applied.
