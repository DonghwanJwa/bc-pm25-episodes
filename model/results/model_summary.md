# Episode classifier (logistic regression, PyTorch)

- Complete-case station-days: 74,572 (train 59,657 / test 14,915)
- Episode rate (overall): 2.51%

## Test-set metrics
| Metric | Value |
|---|---|
| Accuracy | 0.671 |
| Precision | 0.055 |
| Recall | 0.752 |
| F1 | 0.103 |
| ROC-AUC | 0.786 |

## Confusion matrix (test, threshold 0.5)
| | pred ordinary | pred episode |
|---|---|---|
| actual ordinary | 9,732 | 4,808 |
| actual episode | 93 | 282 |

## Standardized coefficients
| Feature | Weight |
|---|---|
| temp_c | -0.189 |
| wspd_ms | -0.917 |
| rh_pct | -0.714 |
| season_Spring | -1.089 |
| season_Summer | +0.723 |
| season_Fall | +0.494 |
| (bias) | -0.569 |
