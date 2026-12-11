# When a Health Log Has Gaps, Should We Reach for a Graph Neural Network?

### A participant-held-out comparison of a time-aware residual graph imputer, the original multi-relational GNN, and simple baselines

**By @juliai**

> **Scope and data note:** This is a research prototype, not a medical tool. mcPHASES is a credentialed PhysioNet dataset. The archive, row-level derivatives, and participant-level outputs remain on an authorized local machine; they are not included here or in the synthetic Colab notebook. The reported hormone measurements are device-recorded, not independently lab-validated.

Health-tracking data are often irregular by design. A person may log symptoms on some days but not others; a wearable may miss a reading; a day may be absent from a table altogether. Those situations are not interchangeable. An explicit null means a row exists but a field has no recorded value. An absent day is a gap in the calendar. Neither means “zero symptoms.”

This project asks two bounded questions. First: can a model reconstruct values that were recorded and then deliberately hidden? Second, in a separate downstream analysis, does filling missing self-reports help predict observed device-measured hormone values?

The new long-run reconstruction comparison uses two graph designs, two simple baselines, and five participant-held-out folds. After tightening validation preprocessing, one full split/mask seed was run because each run was resource-intensive. The time-aware residual graph is the stronger of the two graph models, especially when whole days are hidden. Still, interpolation remains competitive, and the time-aware model reaches its training-step cap before validation-based early stopping. The evidence supports it as the graph design to investigate further—not as a proven replacement for simple imputation.

The downstream hormone-prediction numbers later in this article come from a separate earlier analysis; they were not rerun as part of this longer reconstruction experiment.

## The data and the two tasks

**Dataset.** mcPHASES is a longitudinal release of physiological, hormonal, and self-reported events and symptoms collected alongside menstrual-health wearables. The daily self-report and hormone table used here contains 5,659 rows from 42 participants. Its fields mix continuous device readings, ordered symptom/flow responses, and a nominal flow-color response.

**Two distinct tasks.** We separate **reconstruction** from **hormone prediction**:

- **Reconstruction:** artificially mask an originally observed value and score only that hidden value. The imputer sees the same 17 fields for both architectures: 14 self-report fields and the observed LH, estrogen, and PdG fields. Any particular target is removed from the inputs before prediction; other visible values remain available. Naturally null cells and absent daily rows are never scored as known targets. `phase` is excluded.
- **Hormone prediction:** a separate downstream task uses only the 14 self-report fields to predict an observed LH or estrogen device reading. PdG is exploratory because it is much less available. Hormone columns and `phase` are excluded from the imputer and predictor inputs for that task.

Artificial masking measures reconstruction on values people did record. It cannot establish that the same method recovers values that were naturally unreported. The project does not predict pregnancy, phase, or future cycles; the documentation provides no pregnancy outcome labels.

Why consider a graph? A day can draw context from its other visible fields, nearby calendar days, cycle timing, or other participants with similar visible profiles. Those are different assumptions about where a useful replacement value comes from. The comparison below tests whether explicit cross-field, temporal, cycle, or peer context earns its added complexity.

![Diagram of feature, daily, and participant nodes with temporal and peer links](figures/mcphases-heterogeneous-graph.png)

*Figure 1. The original multi-relational model: visible typed values connect to daily nodes; temporal edges join adjacent calendar days within a participant and interval; and participant nodes exchange messages through similarity links derived from visible profiles. A missing calendar day remains a gap. Masked target values create no input messages. The newer time-aware model is different and has no participant-peer edges.*

## Two architectures, two ways to explain a missing value

The comparison is between two complete imputation systems, not a controlled experiment that changes only one graph edge. Both use the same 17 input fields and typed targets, but they encode context, form decoder heads, optimize different losses, and regularize training differently.

| Design choice | Original multi-relational participant/day GNN | Time-aware residual graph imputer |
|---|---|---|
| **Basic units** | Visible, typed feature values feed daily nodes. Daily states pool into participant nodes. | One state per observed day is encoded from its visible typed values, explicit visibility flags, calendar-gap features, and cycle cues. |
| **Within-person context** | Adjacent calendar-day rows exchange messages; no edge jumps over a missing day. The implementation uses a temporal-neighbor aggregate. | Two edge-conditioned temporal-attention layers connect rows in the same participant × interval within seven study days. Edge attributes encode signed and absolute day gaps. |
| **Cross-person context** | Participant nodes link to up to five fit participants with similar visible feature profiles. Peer messages return to their daily states. A new participant can query fit-participant peers; held-out participants never message one another. | No participant-peer links or participant-ID embeddings. A held-out person's visible sequence supplies its own temporal context; fit-only feature and cycle prototypes provide population context. |
| **Cycle and missingness cues** | The model learns from whichever fields remain visible; it has no separate interpolation base or explicit cycle prototype. | Days-since/until-bleeding cues are computed from visible flow values. The model also calculates a within-person interpolation estimate and distances to the nearest visible values. It keeps the interpolation prior only when inner-validation loss favors it. |
| **Readout and loss** | Field-specific linear heads decode continuous values from normalized `log1p` targets with mean-squared error; ordinal and nominal outputs use softmax classification with cross-entropy. | A shared correction head adjusts the interpolation estimate. Continuous fields use Huber loss, ordinal fields use cumulative threshold logits with binary cross-entropy, and nominal fields use cross-entropy. |
| **Inductive and leakage controls** | Participant IDs are grouping keys, not learned features. Artificial targets are removed from value edges, peer profiles, and per-epoch normalization. | No participant IDs enter model inputs. Hidden targets are removed before interpolation, cycle features, feature prototypes, and temporal inference. Population prototypes use fit rows only. |

The original model is a compact NumPy implementation. It is designed to exploit repeated measurements and share statistical strength across people: visible value messages build daily states, participant states summarize those days, and profile-similar peers provide cross-participant context. That is attractive when people with similar observed profiles may inform one another, but it also asks the model to estimate useful peer structure from only 42 participants.

The newer model is implemented in PyTorch and starts from a different premise: preserve the chronology of each person's repeated measures and make a simple temporal estimate the default. Its attention edges carry actual study-day gaps, so a long gap is not treated as an adjacent day. The cycle prototypes and shared feature nodes summarize visible fit-participant data; the model has no direct route for one test participant to borrow another test participant's values.

This second design maps the data problem to the model deliberately: absent calendar days stay absent, within-person continuity is represented explicitly, and cross-participant heterogeneity is handled by training-only prototypes rather than learned person identities or test-to-test peer links. Its interpolation correction can also fall back toward a transparent baseline when learned context does not help. Conversely, it is not a pure architecture comparison: the typed decoders, losses, training masks, and validation strategy differ, so the results compare the systems as implemented.

The companion PyG notebook is a synthetic teaching translation—not the source of either model's mcPHASES results.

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

**Relation-specific encoder.** The following is the runnable synthetic notebook’s encoder class. It expects a `HeteroData` graph with initialized `day`, `participant`, and `feature_value` stores plus a `feature_id` vector. It illustrates the relation-specific idea only; the reported comparison uses the NumPy multi-relational model and the separate PyTorch time-aware model.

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

## Evaluation: hold out people, then hide observed values

The long-run experiment evaluates **reconstruction only**. It uses all 5,659 daily rows and all 17 reconstruction fields. Five participant-grouped folds keep every interval for one participant together. One complete five-fold comparison used seed 41. Within that run, all methods receive the same held-out participants and the exact same artificially hidden target cells for each mask pattern.

The run tests three patterns at a 20% rate: independent observed cells (`random_cell`), selected whole days (`random_day`), and contiguous calendar blocks (`contiguous_day_block`). A naturally null value is never a label. The outer-test target is hidden from every model before inference and is never used to fit statistics, vocabularies, graph parameters, or model settings. The temporal model's inner-validation targets are used only for early stopping and interpolation-prior selection; that split is drawn from outer-training participants, and its preprocessing is fit on inner-training participants only. The older model's participant profiles use outer-training participants only.

The held-out scores contain 11,744 random-cell targets, 11,599 random-day targets, and 12,163 contiguous-block targets across the five folds.


| Model | Training and selection settings |
|---|---|
| Original multi-relational GNN | 24-dimensional embeddings; 200 fixed training epochs; each epoch uses random-cell masks over 20% of observed fit cells for self-supervision; learning rate 0.01. No test-based selection or early stopping. Fit-only masked loss is logged as a convergence diagnostic. |
| Time-aware residual graph | 48 hidden units; Adam at 0.003; up to 400 optimizer steps. Each step queries about 30% of training participants and masks 10–40% of their observed cells using the three patterns. A participant-held-out 20% inner split evaluates every 10 steps; patience is 8 checks. The interpolation prior is selected on that same inner validation set. |

The two systems use different typed losses, as described above; raw training losses are therefore not comparable across architectures. The fixed-epoch GNN has no validation-based checkpoint selection. The time-aware model's validation-selected candidate uses the interpolation prior in all five outer-fold fits. Every time-aware fit reached the 400-step cap, with its best validation point between steps 380 and 400. That is evidence to extend training before claiming convergence, not evidence that the final weights are fully converged. For the original GNN, fit-only masked loss fell by about 40–44% from the first to last epoch across the five folds, but this training loss does not establish generalization or a plateau.

The reference baselines are fit-participant median/mode and within-participant temporal interpolation. Continuous fields use MAE, ordinal fields use ordinal MAE, and nominal fields use macro-F1 as the primary feature-level metric; balanced accuracy is also computed. Each participant contributes one metric per feature, and the reported feature scores are the mean across participants (with participant SD retained in the aggregate output). This avoids letting longer logs dominate.

![Four-step participant-held-out evaluation protocol](figures/mcphases-validation.png)

*Figure 2. Split people first, then mask observed values. Fit preprocessing and model parameters on training participants; infer from visible held-out inputs; and score only artificially hidden values that were observed in the source. Imputer selection uses only an inner split of outer-training participants.*

### Results: the time-aware design beats the original GNN more often

The table counts which method had the best primary metric for each of the 17 features in the run. Lower error is better for MAE; higher is better for macro-F1.

| Mask pattern | Time-aware residual graph | Original participant/day GNN | Within-person interpolation | Training median/mode |
|---|---:|---:|---:|---:|
| Random cell | 8 / 17 | 2 / 17 | 7 / 17 | 0 / 17 |
| Random day | 13 / 17 | 0 / 17 | 4 / 17 | 0 / 17 |
| Contiguous day block | 8 / 17 | 2 / 17 | 4 / 17 | 3 / 17 |

In direct feature-by-feature comparisons between the two graph models, the time-aware model had the better primary metric on 15/17 random-cell comparisons, all 17 random-day comparisons, and 13/17 contiguous-block comparisons. The original model still won on some fields, particularly under block masking; neither architecture wins every target. The time-aware model's interpolation prior is a meaningful part of the design, not an optional flourish: validation selected it in every outer fold.

For a concrete scale-specific example, the following are participant-equal mean ± SD MAE values for random-day masking, in native device units:

| Feature | Time-aware residual graph | Original participant/day GNN | Within-person interpolation | Training median/mode |
|---|---:|---:|---:|---:|
| LH | 2.790 ± 2.078 | 2.957 ± 2.277 | 2.975 ± 1.799 | 3.557 ± 2.285 |
| Estrogen | 51.473 ± 21.138 | 57.179 ± 30.205 | 53.293 ± 23.757 | 68.783 ± 44.552 |
| PdG, exploratory | 3.967 ± 2.682 | 4.338 ± 3.133 | 3.997 ± 2.718 | 5.703 ± 3.948 |

These examples show both the opportunity and the caution. For estrogen, the time-aware model improves on the original peer GNN and interpolation under random-day masking. For PdG, the time-aware model is close to interpolation and coverage is limited. Across all features, interpolation is still best on 7/17 random-cell and 4/17 random-day comparisons. The most defensible recommendation is therefore to use the time-aware residual graph as the stronger graph candidate, while retaining interpolation as the baseline to beat—not to claim a universal graph win.

These are descriptive participant-held-out results on 42 people from one five-fold split/mask seed, not a significance test or a stable estimate across seeds. Because the encoders, losses, and regularization differ, the observed advantage belongs to the complete time-aware residual system; it does not isolate a causal benefit from temporal attention alone.

## Separate earlier analysis: does GNN-imputed self-report help predict hormone values?

This downstream study is distinct from the single-seed reconstruction run above and was not rerun here. **Matched-row hormone prediction.** The predictor contains the 14 requested self-report fields—flow volume/color, appetite, exercise level, headaches, cramps, sore breasts, fatigue, sleep issue, mood swing, stress, food cravings, indigestion, and bloating—plus original missingness indicators. Hormone columns and `phase` are stripped before imputer fitting and predictor construction. No participant ID enters the model.

The supervised ridge model and preprocessing are the same in both conditions. Fills and GNN parameters are learned on training-participant self-reports only; held-out participants contribute visible self-reports for inductive inference. Each condition is scored on exactly the same held-out rows where its target hormone was observed. Architecture selection takes place inside each outer training fold using three-fold participant-held-out validation over five fixed graph configurations. The selection objective uses LH and estrogen only; PdG cannot influence selection.

Here are the participant-equal mean ± SD errors on the original device-measured scale:

- **Estrogen:** on the same 5,338 held-out values, median/mode fill gave MAE 70.72 ± 40.96 and RMSE 100.34 ± 54.94. GNN-imputed self-reports gave MAE 70.72 ± 40.80 and RMSE 100.25 ± 54.78.
- **LH:** on the same 5,339 held-out values, median/mode fill gave MAE 3.392 ± 1.387 and RMSE 6.768 ± 3.246. GNN imputation gave MAE 3.388 ± 1.401 and RMSE 6.768 ± 3.255.
- **PdG, exploratory:** on the same 1,864 held-out values, median/mode fill gave MAE 4.761 ± 1.974 and RMSE 7.259 ± 2.814. GNN imputation gave MAE 4.786 ± 1.968 and RMSE 7.269 ± 2.801. PdG appeared on 32.9% of daily rows and for 20 of the 42 participants.

These are device-measured values, not independently lab-validated hormone concentrations. The very small LH and estrogen differences do not establish a useful gain, and PdG’s lower coverage makes its result especially uncertain.

![Percent change in participant-equal MAE from median/mode fill](figures/mcphases-hormone-mae-change.png)

*Figure 4. Relative mean participant-equal MAE change after GNN imputation. Values close to zero for estrogen and LH indicate negligible changes; PdG is slightly worse and exploratory. This is a descriptive visualization, not a significance test.*

## What we learned—and what we did not

The measured choice is not “graph or no graph.” Among the two graph designs, the time-aware residual model is the more promising candidate: it beats the original participant-peer GNN on most feature-level comparisons, and its cycle-aware temporal design fits the structure of repeated daily records. But interpolation remains best on many random-cell and random-day tasks, and it is simpler to explain and maintain. For routine reconstruction, keep interpolation as the baseline and require an independently validated gain before adopting either graph model. If the task warrants a learned graph, investigate the time-aware residual design before the original peer-message architecture.

Important limits shape that recommendation:

- **Small independent sample:** the dataset has 42 participants, not 5,659 independent people. This report contains one five-fold split/mask seed, not a clinical validation cohort.
- **Artificial versus natural missingness:** the scores measure reconstruction of observed values after masking; they do not establish recovery of values that were never reported.
- **Training budget:** all five time-aware fits reached 400 steps, with validation minima near the cap. The original model's fit-only loss declined over 200 epochs, but no validation-based stopping was used. Longer training and an inner-validation convergence check are needed before treating either result as final.
- **Different objectives:** the models use different decoder heads, losses, and regularization, so this is a comparison of complete systems, not an isolated test of one graph relation.
- **Uneven coverage and target validity:** PdG has limited coverage and all hormone targets are device-measured, not lab-confirmed ground truth.
- **No pregnancy prediction:** no pregnancy outcomes were used, inferred, or predicted.

The result is a measured preference for the time-aware graph over the original peer GNN, paired with a conservative operational recommendation: keep simple interpolation as the default until the graph's advantage survives a larger participant sample and a longer validation-controlled training run.

## Reproduce safely

**Local reproduction.** The long-run reconstruction comparison processes the credentialed archive locally and emits aggregate results only:

```bash
python3 temporal_graph_experiments.py --archive /secure/local/path/mcphases.zip \
  --experiment imputation --folds 5 --seed 41 --mask-rate 0.2 \
  --max-steps 400 --hidden 48 --branch-epochs 200 \
  --variants temporal_graph --format markdown
```

The separate, earlier hormone-prediction comparison, including exploratory PdG, uses:

```bash
python3 mcphases_imputation.py /secure/local/path/mcphases.zip \
  --hormone-prediction --include-pdg-exploratory \
  --folds 5 --seed 41 --gnn-epochs 35
```

The reconstruction runner uses NumPy and PyTorch; neither experiment requires PyG. Keep the ZIP, inventories, logs, and per-participant outputs outside Git.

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
