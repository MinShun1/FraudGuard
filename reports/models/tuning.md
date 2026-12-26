# Stage B: tuning

| Search | Trials | Limit extended | Best mean recall at 5% FPR | Best choice |
|---|---:|---|---:|---|
| `gradient_boosting/s1` | 25 | no | 0.5750 | {'fraud_weight': 15.0, 'legitimate_per_fraud': 2, 'strategy': 's1'} |
| `gradient_boosting/s2` | 10 | yes | 0.5778 | {'class_weighting': 'sqrt_balanced', 'strategy': 's2'} |
| `gradient_boosting/s3` | 13 | no | 0.5711 | {'legitimate_per_fraud': 20, 'strategy': 's3'} |
| `xgboost/s1` | 25 | no | 0.5842 | {'fraud_weight': 15.0, 'legitimate_per_fraud': 2, 'strategy': 's1'} |
| `xgboost/s2` | 25 | no | 0.5887 | {'class_weighting': 'sqrt_balanced', 'strategy': 's2'} |
| `xgboost/s3` | 25 | no | 0.5873 | {'legitimate_per_fraud': 10, 'strategy': 's3'} |

Continued from their journals after an interruption (protocol A1.12): `gradient_boosting/s2` (2x).

Re-run after a memory stop, with the owner's approval: `gradient_boosting/s2` trial 3.
