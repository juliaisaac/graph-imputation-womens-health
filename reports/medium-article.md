# When a Health Log Has Gaps, Should We Reach for a Graph Neural Network?

### A leakage-aware study of temporal and participant message passing on mcPHASES—and a reminder that a clever model still has to beat a simple baseline

**By @juliai**

> **Scope and data note:** This is a research prototype, not a medical tool. mcPHASES is a credentialed PhysioNet dataset. The archive, row-level derivatives, and participant-level outputs remain on an authorized local machine; they are not included here or in the synthetic Colab notebook. The reported hormone measurements are device-recorded, not independently lab-validated.

Health-tracking data are often irregular by design. A person may log symptoms on some days but not others; a wearable may miss a reading; a day may be absent from a table altogether. Those situations are not interchangeable. An explicit null means a row exists but a field has no recorded value. An absent day is a gap in the calendar. Neither means “zero symptoms.”

This project asks two bounded questions. First: can a model reconstruct values that were recorded and then deliberately hidden? Second: if self-reports are missing, does graph-based imputation help predict observed device-measured hormone values?

The answer is deliberately modest. On this 42-participant dataset, temporal interpolation was often the strongest reconstruction baseline. A heterogeneous graph model was feasible and leakage-controlled, but it did not consistently outperform simpler methods. In the downstream task, GNN-imputed self-reports barely changed estrogen or LH error and slightly increased exploratory PdG error.

That negative result is the point of a careful comparison: a more elaborate model should have to earn its complexity.

## The data and the two tasks

**Dataset.** mcPHASES is a longitudinal release of physiological, hormonal, and self-reported events and symptoms collected alongside menstrual-health wearables. The daily self-report and hormone table used here contains 5,659 rows from 42 participants. Its fields mix continuous device readings, ordered symptom/flow responses, and a nominal flow-color response.

**Two distinct tasks.** We separate **reconstruction** from **hormone prediction**:

- **Reconstruction:** artificially mask an originally observed self-report or hormone value, infer it from visible information, and score only the hidden observed value. Naturally null cells and absent daily rows are never scored as known targets.
- **Hormone prediction:** use only the 14 requested self-report fields to predict an observed LH or estrogen device reading. PdG is exploratory because it is much less available. All hormones and `phase` are excluded from imputer and predictor inputs.

Artificial masking measures reconstruction on values people did record. It cannot establish that the same method recovers values that were naturally unreported. The project does not predict pregnancy, phase, or future cycles; the documentation provides no pregnancy outcome labels.

Why consider a graph? A report can draw context from other visible reports on that day, adjacent calendar days, and other participants with similar visible profiles. The graph makes those relations explicit and lets each relation contribute a different message. The idea is a task-specific combination of heterogeneous message passing and inductive participant context—not a claim that graph imputation itself is unprecedented.

![Diagram of feature, daily, and participant nodes with temporal and peer links](figures/mcphases-heterogeneous-graph.png)

*Figure 1. Three contexts enter the encoder: visible typed values connect to daily nodes; temporal edges join only adjacent calendar days within a participant and interval; and participant nodes exchange messages through similarity links derived from visible profiles. A missing calendar day remains a gap. Masked target values create no input messages.*

## Architecture: model the relationships, not the identifiers

**Graph schema.** The graph has three node roles:

1. **Feature-value nodes** represent visible values and their feature types.
2. **Daily nodes** aggregate same-day evidence and send/receive temporal messages.
3. **Participant nodes** pool daily states, exchange messages with similar participants, and return participant context to their daily states.

Message relations are distinct: visible feature-to-day, day-to-participant, participant-to-day, participant-profile peer, and adjacent-calendar-day. The encoder is shared across participants. There are no learned participant-ID embeddings. IDs are used only as local grouping keys to define graph structure, participant-held-out folds, and participant-equal scores.

Peer links are inductive. During fit, the model learns from the fit participants. At query time, a held-out participant can ask for messages from fit participants, but held-out participants never message one another. The similarity profiles are calculated from visible self-reports only; they do not contain masked targets, hormone labels, phase, or participant identifiers.

Temporal edges respect the calendar. Rows on day 2 and day 4 are not neighbors if day 3 is absent. Treating them as adjacent would make the model invent continuity where the data contain a gap.

The project implementation uses a compact NumPy encoder with field-specific feature/value embeddings and typed readout heads. Continuous values use a transformed numeric target; ordered responses use ordinal outputs; nominal responses use categorical outputs. Relation-specific transformations carry temporal and participant messages. The companion PyG notebook is a synthetic teaching translation—not the source of the reported clinical-data experiment.

### A runnable PyG sketch: preserve calendar gaps

**Calendar-aware edge example.** This first snippet runs on its own with NumPy, PyTorch, and PyG. It creates a tiny synthetic graph whose observed days are 0, 1, 2, 4, and 5. The temporal relation has edges across one-day intervals only; day 3 remains a gap. No mcPHASES data are used.

```python
import numpy as np
import torch
from torch_geometric.data import HeteroData

calendar_days = np.array([0, 1, 2, 4, 5])
edges = []
for left in range(len(calendar_days) - 1):
    if calendar_days[left + 1] - calendar_days[left] == 1:
        right = left + 1
        edges.extend([(left, right), (right, left)])

graph = HeteroData()
graph["day"].x = torch.tensor(calendar_days, dtype=torch.float32).view(-1, 1)
graph["day", "adjacent_calendar_day", "day"].edge_index = torch.tensor(
    np.asarray(edges).T, dtype=torch.long
)

# Only visible values have feature-to-day edges.
graph["feature_value"].x = torch.tensor([[0.2], [1.0], [0.6]])
graph["feature_value", "visible_on", "day"].edge_index = torch.tensor(
    [[0, 1, 2], [0, 0, 1]], dtype=torch.long
)
assert graph["day", "adjacent_calendar_day", "day"].edge_index.size(1) == 6
```

In the full notebook, feature-value nodes also carry feature embeddings; daily nodes belong to participants; and visible-profile peer edges use fit participants as sources. The graph builder includes assertions that changing masked target values cannot alter inputs, profiles, or edges.

### Relation-specific GraphSAGE encoder

**Relation-specific encoder.** The following is the runnable synthetic notebook’s encoder class. It expects a `HeteroData` graph with initialized `day`, `participant`, and `feature_value` stores plus a `feature_id` vector. The actual study uses a NumPy implementation, so this is not a snippet for reproducing reported metrics.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HeteroConv, SAGEConv


class ToyHeteroImputer(nn.Module):
    def __init__(self, metadata, num_features, hidden_dim=32, layers=3):
        super().__init__()
        self.day_encoder = nn.Linear(1, hidden_dim)
        self.participant_encoder = nn.Linear(1, hidden_dim)
        self.value_encoder = nn.Linear(2, hidden_dim)
        self.feature_embedding = nn.Embedding(num_features, hidden_dim)
        self.convs = nn.ModuleList([
            HeteroConv(
                {
                    edge_type: SAGEConv((-1, -1), hidden_dim)
                    for edge_type in metadata[1]
                },
                aggr="sum",
            )
            for _ in range(layers)
        ])
        self.readout = nn.Linear(hidden_dim, 1)

    def forward(self, data):
        x_dict = {
            "day": self.day_encoder(data["day"].x),
            "participant": self.participant_encoder(data["participant"].x),
            "feature_value": (
                self.value_encoder(data["feature_value"].x)
                + self.feature_embedding(data["feature_value"].feature_id)
            ),
        }
        for conv in self.convs:
            update = conv(x_dict, data.edge_index_dict)
            x_dict = {
                kind: F.relu(state + update[kind])
                for kind, state in x_dict.items()
            }
        return self.readout(x_dict["feature_value"]).squeeze(-1)
```

Each `HeteroConv` relation has its own GraphSAGE transformation. A nearby-day message and a similar-participant message therefore need not mean the same thing. Residual updates preserve the node’s current representation while incorporating relation-specific neighborhood context.

### Hide targets before graph construction

**Training-mask example.** This training excerpt is used after the notebook creates `visible`, `train_targets`, `graph`, and the target indices. The graph and preprocessing are built from `visible`; hidden values are consulted only as labels for loss or scoring.

```python
model = ToyHeteroImputer(graph.metadata(), NUM_FEATURES)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

for _ in range(60):
    optimizer.zero_grad()
    prediction = model(graph)
    loss = F.mse_loss(
        prediction[train_target_ids],
        target_values[train_target_ids],
    )
    loss.backward()
    optimizer.step()

model.eval()
with torch.no_grad():
    heldout_prediction = model(graph)[query_target_ids]
```

MSE is appropriate here only because the notebook’s toy fields are continuous. The research implementation uses output heads and losses appropriate to continuous, ordinal, and categorical features. A target mask is sampled only from originally observed values; natural nulls are neither changed to zero nor turned into labels.

## Evaluation: isolate people, targets, and missingness patterns

**Participant-held-out design.** The outer evaluation uses five participant-grouped folds. All intervals for one participant stay in the same fold. Imputation statistics, vocabularies, and graph parameters are fit using training participants. Artificially hidden targets are excluded from the input edges, profile similarities, and normalization. Test-time graph construction uses a held-out participant’s visible self-report values and fit-participant peers only.

Three missingness patterns test different failure modes:

- **Random cell:** independent observed values are hidden.
- **Random day:** observed values from selected days are hidden together.
- **Contiguous day block:** a run of nearby days is hidden, removing local temporal clues.

We compare training median/mode, within-participant temporal interpolation, temporal-neighbor and participant-profile-neighbor baselines, the full GNN, and three graph ablations: no participant edges, no temporal edges, and feature-only. Continuous outputs use MAE/RMSE; ordered fields use ordinal MAE and classification metrics; nominal fields use macro-F1 and balanced accuracy. We calculate each participant’s metric first, then report mean ± sample standard deviation across participants. That prevents participants with longer logs from dominating.

![Four-step participant-held-out evaluation protocol](figures/mcphases-validation.png)

*Figure 2. Split people first, then mask observed values. Fit preprocessing and model parameters on training participants; infer from visible held-out inputs; and score only artificially hidden values that were observed in the source. The separate hormone-prediction task selects among fixed configurations inside the training folds.*

### Reconstruction result: temporal structure is a tough baseline

**Aggregate reconstruction results.** Across 17 features, within-participant temporal interpolation was best or tied-best on 16/17 features under random-cell masking, 17/17 under random-day masking, and 11/17 under contiguous-day-block masking. The full GNN was uniquely best on zero features in all three settings. Under block masking, it tied for best on three features.

This is not a reason to discard graphs. It is evidence that local temporal information is already strong in this dataset and that added participant context did not consistently justify its complexity. It also shows why the evaluation needs multiple mask designs: block masking removes the nearest temporal clues and changes which methods remain competitive.

### Ablations: relation value depends on the target

**Relation ablation.** In the contiguous-block experiment, removing a relation can move error in either direction. For LH, the full GNN’s participant-equal MAE was 3.833 ± 2.379; removing participant edges yielded 3.829 ± 2.394, and removing temporal edges yielded 3.802 ± 2.453. Yet the temporal-neighbor baseline reached 3.659 ± 2.553, and training median/mode reached 3.748 ± 2.525. These are relation-level sensitivity checks—not SHAP-style feature attribution and not evidence that a relation has a causal effect.

For estrogen, removing temporal edges reduced the full-GNN MAE from 75.94 ± 60.13 to 75.52 ± 60.95, while temporal interpolation was substantially lower at 70.07 ± 42.49. For exploratory PdG, the full GNN scored 4.008 ± 2.591; the no-temporal ablation was 3.868 ± 2.902 and median/mode was 3.779 ± 3.106. The standard deviations are large relative to many differences, so these are descriptive comparisons, not evidence of stable superiority.

![Contiguous-block hormone reconstruction ablation comparison](figures/mcphases-ablation-comparison.png)

*Figure 3. Participant-equal MAE ± SD for hormone fields under contiguous-day-block masking. Each column has its own color ranking because hormone scales differ; lower MAE is better. The graph ablations change results, but no single graph configuration dominates the simple baselines. PdG is exploratory.*

For the distinct downstream hormone-prediction experiment, nested inner-CV selected the full graph in one of five outer folds, the feature-only graph in two, and the graph without participant edges in two. That variation is a useful diagnostic: participant message passing was not consistently selected, even when the goal changed from reconstructing a field to predicting a separate device reading.

## Does GNN-imputed self-report help predict hormone values?

**Matched-row hormone prediction.** The predictor contains the 14 requested self-report fields—flow volume/color, appetite, exercise level, headaches, cramps, sore breasts, fatigue, sleep issue, mood swing, stress, food cravings, indigestion, and bloating—plus original missingness indicators. Hormone columns and `phase` are stripped before imputer fitting and predictor construction. No participant ID enters the model.

The supervised ridge model and preprocessing are the same in both conditions. Fills and GNN parameters are learned on training-participant self-reports only; held-out participants contribute visible self-reports for inductive inference. Each condition is scored on exactly the same held-out rows where its target hormone was observed. Architecture selection takes place inside each outer training fold using three-fold participant-held-out validation over five fixed graph configurations. The selection objective uses LH and estrogen only; PdG cannot influence selection.

Here are the participant-equal mean ± SD errors on the original device-measured scale:

- **Estrogen:** on the same 5,338 held-out values, median/mode fill gave MAE 70.72 ± 40.96 and RMSE 100.34 ± 54.94. GNN-imputed self-reports gave MAE 70.72 ± 40.80 and RMSE 100.25 ± 54.78.
- **LH:** on the same 5,339 held-out values, median/mode fill gave MAE 3.392 ± 1.387 and RMSE 6.768 ± 3.246. GNN imputation gave MAE 3.388 ± 1.401 and RMSE 6.768 ± 3.255.
- **PdG, exploratory:** on the same 1,864 held-out values, median/mode fill gave MAE 4.761 ± 1.974 and RMSE 7.259 ± 2.814. GNN imputation gave MAE 4.786 ± 1.968 and RMSE 7.269 ± 2.801. PdG appeared on 32.9% of daily rows and for 20 of the 42 participants.

These are device-measured values, not independently lab-validated hormone concentrations. The very small LH and estrogen differences do not establish a useful gain, and PdG’s lower coverage makes its result especially uncertain.

![Percent change in participant-equal MAE from median/mode fill](figures/mcphases-hormone-mae-change.png)

*Figure 4. Relative mean participant-equal MAE change after GNN imputation. Values close to zero for estrogen and LH indicate negligible changes; PdG is slightly worse and exploratory. This is a descriptive visualization, not a significance test.*

## What we learned—and what we did not

**Interpretation and limits.** The study’s contribution is the implemented evaluation discipline: typed feature handling; visible-only graph construction; participant-held-out inference; explicit calendar gaps; multiple missingness patterns; relation ablations; and a matched-row downstream comparison. The model is not a clinical mechanism, and peer similarity is not evidence that two participants are biologically related.

Important limitations remain:

- **Small independent sample:** there are 42 participants, not 5,659 independent people.
- **Artificial versus natural missingness:** masked-observed reconstruction cannot tell us how well values that were never reported can be recovered.
- **Uneven coverage:** PdG is observed for 20 participants, so its evaluation is exploratory.
- **Device target validity:** the measured hormone values are not lab-confirmed ground truth.
- **No pregnancy outcomes:** no pregnancy labels were used or predicted.
- **No established graph advantage:** the current results support simple baselines as the more defensible choice when prediction performance is the objective.

The outcome is not “the graph works.” It is: **this study did not demonstrate that graph imputation improves reconstruction or downstream hormone prediction over simpler alternatives.** For longitudinal health data, a trustworthy negative result is more useful than a complex model with a leaky or mismatched score.

## Reproduce safely

**Local reproduction.** The actual credentialed archive is processed locally. With authorized access, the project’s aggregate imputation report can be regenerated with:

```bash
python3 mcphases_imputation.py /secure/local/path/mcphases.zip \
  --folds 5 --seed 41 --mask-rate 0.2 --gnn-epochs 35 \
  --embedding-dim 24
```

The separate hormone-prediction comparison, including exploratory PdG, uses:

```bash
python3 mcphases_imputation.py /secure/local/path/mcphases.zip \
  --hormone-prediction --include-pdg-exploratory \
  --folds 5 --seed 41 --gnn-epochs 35
```

Both commands emit aggregate summaries. Keep the ZIP, inventories, logs, and per-participant outputs outside Git. The source experiment uses NumPy; it does not require PyG.

The [synthetic-only Colab notebook](https://colab.research.google.com/github/juliaisaac/graph-imputation-womens-health/blob/juliaisaac-mcphases-data-inventory/reports/mcphases_graph_imputation_colab.ipynb) demonstrates the PyG graph, missing-calendar-day edge checks, hidden-target leakage assertions, a matched train-only baseline, and participant/temporal edge ablations. It creates toy values in memory and never reads the restricted archive. A successful synthetic notebook run is a code demonstration, not an mcPHASES result.

## References

**References.**

1. Lin, G., Li, J. Y., Kalani, K., Truong, K., & Mariakakis, A. (2026). *mcPHASES: A Dataset of Physiological, Hormonal, and Self-reported Events and Symptoms for Menstrual Health Tracking with Wearables* (version 1.0.1). PhysioNet. [doi:10.13026/ccxq-br61](https://doi.org/10.13026/ccxq-br61).
2. Lin, G., Li, J. Y., Kalani, K., Truong, K., et al. (2026). A longitudinal dataset of physiological, hormonal, metabolic, and self-reported menstrual health data. *Scientific Data, 13*, 411. [doi:10.1038/s41597-026-06805-3](https://www.nature.com/articles/s41597-026-06805-3).
3. Hamilton, W. L., Ying, R., & Leskovec, J. (2017). Inductive representation learning on large graphs. *NeurIPS*. [arXiv:1706.02216](https://arxiv.org/abs/1706.02216).
4. Schlichtkrull, M., Kipf, T. N., Bloem, P., van den Berg, R., Titov, I., & Welling, M. (2018). Modeling relational data with graph convolutional networks. *ESWC*. [arXiv:1703.06103](https://arxiv.org/abs/1703.06103).
5. Fey, M. & Lenssen, J. E. (2019). Fast graph representation learning with PyTorch Geometric. *ICLR Workshop on Representation Learning on Graphs and Manifolds*. [arXiv:1903.02428](https://arxiv.org/abs/1903.02428).
6. PyTorch Geometric. [Heterogeneous graph learning documentation](https://pytorch-geometric.readthedocs.io/en/latest/notes/heterogeneous.html).

**Medium account:** `@juliai`
