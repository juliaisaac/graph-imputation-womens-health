# Predicting device-measured hormones from self-reported inputs

Aggregate-only participant-held-out evaluation. All conditions use the same observed held-out hormone rows; no identifiers or row-level predictions are emitted.

- Participants: 42
- Daily rows: 5659
- Participant-level folds: 5
- GNN: 35 epochs; nested inner-CV selected from 5 architecture configurations
- Selected architecture counts across outer folds: {'feature_only_dim24': 2, 'full_dim24': 1, 'no_participant_edges_dim24': 2}
- Supervised ridge alpha: 10.0
- Target fit: log1p fit; inverse-transformed predictions scored on original scale
- Predictors: self-reported flow volume/color, appetite, exercise level, symptoms, and original missingness indicators only.
- LH, estrogen, PdG, and `phase` are stripped before imputer fitting and predictor design. Participant identifiers only define CV/graph grouping and participant-level metrics; no identifier values or embeddings are features.
- Hormone targets are device-measured LH and estrogen, not independently lab-validated ground truth.
- PdG is excluded because it is null in about 67% of daily rows.
- Architecture selection uses inner participant-held-out CV within each outer training partition. The fixed ridge model and alpha are not tuned; selection minimizes the average LH/estrogen participant-equal validation MAE ratio versus the median/mode condition.
- Search varies embedding dimension (12 vs 24) and removes participant and/or temporal message relations. Outer test participants do not affect architecture selection.
- Metrics are computed per participant, then summarized as mean ± sample standard deviation across participants; units are the original hormone scale.

## Results

| Target | Condition | Observed held-out targets | Participants | MAE | RMSE |
|---|---|---:|---:|---:|---:|
| `estrogen` | train_median_mode | 5338 | 42 | 70.72 ± 40.96 | 100.3 ± 54.94 |
| `estrogen` | tuned_gnn_imputed | 5338 | 42 | 70.72 ± 40.8 | 100.2 ± 54.78 |
| `lh` | train_median_mode | 5339 | 42 | 3.392 ± 1.387 | 6.768 ± 3.246 |
| `lh` | tuned_gnn_imputed | 5339 | 42 | 3.388 ± 1.401 | 6.768 ± 3.255 |

These results measure held-out association/prediction of device-recorded hormone values from self-reports; they do not establish clinical prediction, causal relationships, lab validity, or recovery of naturally missing inputs.
