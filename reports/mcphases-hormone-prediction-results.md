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
- Hormone targets are device-measured wearable values, not independently lab-validated ground truth.
- PdG is exploratory only because daily coverage is sparse; it is scored on the same held-out participant folds but does not influence architecture selection.
- Architecture selection uses inner participant-held-out CV within each outer training partition, minimizing the average LH/estrogen participant-equal validation MAE ratio versus median/mode filling. The fixed ridge model and alpha are not tuned; PdG does not affect selection.
- Search varies embedding dimension (12 vs 24) and removes participant and/or temporal message relations. Outer test participants do not affect architecture selection.
- Metrics are computed per participant, then summarized as mean ± sample standard deviation across participants; units are the original hormone scale.

## Target coverage

| Target | Observed daily rows | Daily-row coverage | Participants with observations | Participant coverage |
|---|---:|---:|---:|---:|
| `estrogen` | 5338 | 94.3% | 42 | 100.0% |
| `lh` | 5339 | 94.3% | 42 | 100.0% |
| `pdg` | 1864 | 32.9% | 20 | 47.6% |

## Results

| Target | Condition | Observed held-out targets | Participants | MAE | RMSE |
|---|---|---:|---:|---:|---:|
| `estrogen` | train_median_mode | 5338 | 42 | 70.72 ± 40.96 | 100.3 ± 54.94 |
| `estrogen` | tuned_gnn_imputed | 5338 | 42 | 70.72 ± 40.8 | 100.2 ± 54.78 |
| `lh` | train_median_mode | 5339 | 42 | 3.392 ± 1.387 | 6.768 ± 3.246 |
| `lh` | tuned_gnn_imputed | 5339 | 42 | 3.388 ± 1.401 | 6.768 ± 3.255 |
| `pdg` | train_median_mode | 1864 | 20 | 4.761 ± 1.974 | 7.259 ± 2.814 |
| `pdg` | tuned_gnn_imputed | 1864 | 20 | 4.786 ± 1.968 | 7.269 ± 2.801 |

These results measure held-out association/prediction of device-recorded hormone values from self-reports; they do not establish clinical prediction, causal relationships, lab validity, or recovery of naturally missing inputs.
