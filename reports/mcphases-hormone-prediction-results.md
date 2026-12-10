# Predicting device-measured hormones from self-reported inputs

Aggregate-only participant-held-out evaluation. All conditions use the same observed held-out hormone rows; no identifiers or row-level predictions are emitted.

- Participants: 42
- Daily rows: 5659
- Participant-level folds: 5
- GNN: 35 epochs, 24-dimensional shared inductive encoder
- Supervised ridge alpha: 10.0
- Target fit: log1p fit; inverse-transformed predictions scored on original scale
- Predictors: self-reported flow volume/color, appetite, exercise level, symptoms, and original missingness indicators only.
- LH, estrogen, PdG, and `phase` are stripped before imputer fitting and predictor design. Participant identifiers only define CV/graph grouping and participant-level metrics; no identifier values or embeddings are features.
- Hormone targets are device-measured LH and estrogen, not independently lab-validated ground truth.
- PdG is excluded because it is null in about 67% of daily rows.
- Metrics are computed per participant, then summarized as mean ± sample standard deviation across participants; units are the original hormone scale.

## Results

| Target | Condition | Observed held-out targets | Participants | MAE | RMSE |
|---|---|---:|---:|---:|---:|
| `estrogen` | train_median_mode | 5338 | 42 | 70.72 ± 40.96 | 100.3 ± 54.94 |
| `estrogen` | gnn_imputed | 5338 | 42 | 70.91 ± 40.94 | 100.4 ± 54.86 |
| `lh` | train_median_mode | 5339 | 42 | 3.392 ± 1.387 | 6.768 ± 3.246 |
| `lh` | gnn_imputed | 5339 | 42 | 3.393 ± 1.399 | 6.77 ± 3.251 |

These results measure held-out association/prediction of device-recorded hormone values from self-reports; they do not establish clinical prediction, causal relationships, lab validity, or recovery of naturally missing inputs.
