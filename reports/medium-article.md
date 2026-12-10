# When a Health Log Has Gaps, Should We Reach for a Graph Neural Network?

### A leakage-aware test of temporal and participant message passing on mcPHASES—and a reminder that a clever model still has to beat a simple baseline

**By @juliai**

> **Scope and data note:** This is a research prototype, not a medical tool. mcPHASES is a credentialed PhysioNet dataset. The archive and participant-level outputs remain on an authorized local machine; they are not included in this repository or the companion Colab. The reported hormone measurements are device-recorded, not independently lab-validated.

Women's health tracking data rarely arrive as tidy, complete tables. A person may log symptoms on some days and not others. Wearables may have their own gaps. A missing value is not necessarily a zero, and an empty day is not necessarily a day with no symptoms. That distinction matters before we choose a model.

This project asks a modest question: **when daily self-report and hormone observations are missing, can a graph neural network reconstruct values that were recorded but deliberately hidden?** A second, separate experiment asks whether imputed self-reports help predict device-measured hormone values.

The short answer is useful precisely because it is not a victory lap: on this small dataset, graph message passing was technically feasible, but it did not consistently beat simpler methods. For self-report reconstruction, within-person temporal interpolation was often the strongest method. For downstream hormone prediction, GNN imputation made essentially no difference for LH or estrogen and was slightly worse for exploratory PdG.

That result is not a failure of the project. It is the answer to an experiment designed to let a simple baseline win.

## What is mcPHASES, and what is the task?

mcPHASES is a longitudinal dataset of physiological, hormonal, and self-reported events and symptoms collected in the context of menstrual health tracking with wearables. The release used here is version 1.0.1. The daily self-report/hormone table contains **5,659 daily rows from 42 participants**. It combines heterogeneous fields: hormone measurements, ordered symptom and flow responses, and a nominal flow-color response.

The task is **masked-observed reconstruction**, not prediction of pregnancy, menstrual phase, or future cycles. We begin with values that were actually observed, hide a subset, and score a model only on those hidden values. Naturally null cells and absent daily rows are not treated as zeros, and they are not counted as known targets. This lets us measure reconstruction under controlled artificial masks. It does *not* prove we can recover values that were naturally unreported.

Why consider a graph at all? A daily value can depend on several contexts at once:

1. **Within-day context:** Other visible reports from the same day.
2. **Temporal context:** Reports on immediately adjacent calendar days for the same participant and study interval.
3. **Participant context:** Similar visible reporting profiles from other participants.

A table-based model can use these too, but a graph makes the relationships explicit and allows different message functions for each relationship. The design is inspired by inductive graph learning and heterogeneous message passing—not a claim that this particular architecture is unprecedented.

![Diagram of feature, daily, and participant nodes with temporal and peer links](figures/mcphases-heterogeneous-graph.png)

*Figure 1. The graph encodes the relationships we want the model to use. Typed visible values send messages to daily nodes; calendar-adjacent days connect only within the same participant and interval; daily nodes pool into participant nodes; and participants exchange messages through similarity links based on visible profiles. A missing calendar day remains a gap.*

## The graph design follows the data's structure

The evaluated model represents visible feature values as typed messages to daily observation nodes. A daily node receives those messages and, when available, messages from the preceding and following calendar days. There is no temporal edge across an absent day. Daily states pool into a participant node; participant nodes can aggregate states from up to five participants with similar visible self-report profiles. The peer-updated participant representation then returns to that participant's daily nodes.

The encoder is shared across participants. There are no learned participant-ID embeddings: participant identifiers are only keys used to group rows, construct graph topology, hold out participants, and calculate participant-equal metrics. During inference, a held-out participant may connect to fit participants, but held-out participants do not connect to one another.

The outputs are typed to match the targets. Hormone values are nonnegative continuous measurements; ordered symptom/flow responses are treated as ordinal; flow color is nominal. The ordinal labels use a documented severity ordering, an assumption worth revisiting if the questionnaire semantics suggest otherwise. `phase` is excluded as both input and target. The original implementation uses shared NumPy parameter arrays and explicit gradient updates, so the experiment does **not** depend on PyTorch Geometric. The PyG code below is an educational translation of the graph schema—not the code that produced the reported numbers.

### A PyG view of the heterogeneous graph

In PyG, a `HeteroData` object gives each node and relation its own typed store.
The first snippet is **schema pseudocode, not a runnable cell**: names such as
`day_features` and `visible_value_edges` stand for tensors that a real data
pipeline must construct. The runnable synthetic example is in the Colab
notebook.

```python
from torch_geometric.data import HeteroData

data = HeteroData()

# One node per daily observation, participant, and feature-value slot.
data["day"].x = day_features
data["participant"].x = participant_features  # no ID embeddings
data["feature_value"].x = visible_value_features

# Only visible values get edges into a day. Hidden values are not inputs.
data["feature_value", "visible_on", "day"].edge_index = visible_value_edges

# Temporal edges are only for adjacent calendar days in the same interval.
data["day", "next_calendar_day", "day"].edge_index = adjacent_day_edges

data["day", "belongs_to", "participant"].edge_index = day_participant_edges
data["participant", "has_day", "day"].edge_index = day_participant_edges.flip(0)

# For held-out queries, peer sources are fit participants only.
data["participant", "visible_profile_peer", "participant"].edge_index = peer_edges
```

In an implementation, the feature-value nodes carry a field type and the visible value encoding. A masked target node may still be a query for prediction, but its value must be blanked and its input edge omitted. That is the distinction between “the model knows a slot is missing” and “the model accidentally sees the answer.”

### Relation-specific message passing

The next snippet is an **API sketch, not a complete model**: it illustrates
PyG's relation-specific aggregation, but requires initialized node tensors and
a matching `HeteroData` graph before it can run. The actual study's NumPy
encoder uses relation-specific matrices and explicit backpropagation.

```python
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HeteroConv, SAGEConv

class HeterogeneousEncoder(nn.Module):
    def __init__(self, metadata, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleList([
            HeteroConv(
                {
                    edge_type: SAGEConv((-1, -1), hidden_dim)
                    for edge_type in metadata[1]
                },
                aggr="sum",
            )
            for _ in range(2)
        ])

    def forward(self, x_dict, edge_index_dict):
        for layer in self.layers:
            messages = layer(x_dict, edge_index_dict)
            x_dict = {
                node_type: F.relu(x + messages.get(node_type, 0))
                for node_type, x in x_dict.items()
            }
        return x_dict
```

Relation types matter here. A temporal message means “nearby day,” while a participant-peer message means “similar visible profile.” Sharing one untyped edge function would erase that distinction.

### Mask the input before building the graph

This last snippet is **training-loop pseudocode**: `observed_mask`,
`sampled_mask`, `rows`, and `target_values` must come from the caller's
preprocessing pipeline. Self-supervision creates targets from observed cells
only. If `observed_mask` distinguishes recorded values from true nulls, the
training mask is sampled from `observed_mask`; the model input uses only the
visible subset. The scoring mask is the artificially hidden subset.

```python
import torch
import torch.nn.functional as F

artificial_targets = observed_mask & sampled_mask
visible_mask = observed_mask & ~artificial_targets

# Build feature-to-day edges, profiles, and normalization from visible_mask only.
graph = build_graph(rows, visible_mask, fit_participants=fit_ids)
prediction = model(graph)

# Loss is evaluated only where an originally observed value was hidden.
loss = F.mse_loss(
    prediction[artificial_targets],
    target_values[artificial_targets],
)
```

The real model uses task-appropriate losses and metrics rather than one MSE for every field. The key invariant is the same: a target selected for scoring must not affect normalization, feature edges, peer profiles, message passing, or training inputs.

## Evaluation designed around leakage risks

The outer evaluation uses five folds grouped by participant. Each participant—and all of their intervals—belongs to only one fold. In the training participants, artificial targets are excluded from feature edges, visible participant profiles, and per-epoch normalization. For a held-out participant, peer links point only to fit participants, and the graph is built from visible self-report inputs.

We tested three artificial missingness patterns:

- **Random cell:** hide individual observed values.
- **Random day:** hide observed values across selected days.
- **Contiguous day block:** hide a span of neighboring days to test a harder temporal gap.

The evaluation compares median/mode fill, within-participant temporal interpolation, temporal and participant-profile neighbor baselines, the full multi-relational GNN, and ablations that remove participant edges, temporal edges, or both. Continuous fields use MAE/RMSE; ordinal and categorical fields use type-appropriate metrics such as ordinal MAE, macro-F1, and balanced accuracy. Metrics are first calculated per participant, then summarized as mean and sample standard deviation across participants.

![Four-step participant-held-out evaluation protocol](figures/mcphases-validation.png)

*Figure 2. Split participants before fitting. Fit preprocessing and graph parameters on fit participants, infer on visible held-out inputs, and score only masked values that were observed in the source. The separate downstream prediction task uses an inner participant split for architecture selection; the outer held-out participants never select the architecture.*

The main imputation result was clear across the three mask patterns:

| Artificial mask | Temporal interpolation best or tied on | Full GNN uniquely best on | Full GNN tied for best on |
|---|---:|---:|---:|
| Random cell | 16 / 17 features | 0 / 17 | 0 / 17 |
| Random day | 17 / 17 features | 0 / 17 | 0 / 17 |
| Contiguous day block | 11 / 17 features | 0 / 17 | 3 / 17 |

This is not evidence that interpolation is universally right. It says that, on this dataset and these artificial masks, simple temporal structure was already a strong signal. The GNN ablations sometimes changed results feature by feature, but no graph configuration delivered a consistent across-feature advantage. That is exactly why ablations and non-neural baselines belong in a graph project.

## Does better imputation help predict hormones?

We also tested a downstream question: if we fill missing self-reports with the GNN instead of training-partition median/mode values, does a fixed ridge model better predict device-measured LH or estrogen?

The predictor set contains the 14 requested self-report fields plus original missingness indicators. Hormone values and `phase` are stripped from the predictor-side records before imputer fitting and predictor construction. The ridge model is fit on training participants only; both conditions use the same held-out rows where the target hormone is observed. Architecture selection takes place inside each outer training fold using three-fold participant-held-out validation and a fixed five-configuration search. The selection objective is based on LH and estrogen only. PdG is excluded from selection and reported separately as exploratory.

We report MAE and RMSE on the original device-measured scale. The table shows participant-equal mean ± sample standard deviation. These are descriptive comparisons, not evidence of statistical significance.

| Target | Observed held-out values | Median/mode MAE | GNN-imputed MAE | Median/mode RMSE | GNN-imputed RMSE |
|---|---:|---:|---:|---:|---:|
| Estrogen | 5,338 | 70.72 ± 40.96 | 70.72 ± 40.80 | 100.34 ± 54.94 | 100.25 ± 54.78 |
| LH | 5,339 | 3.392 ± 1.387 | 3.388 ± 1.401 | 6.768 ± 3.246 | 6.768 ± 3.255 |
| PdG* | 1,864 | 4.761 ± 1.974 | 4.786 ± 1.968 | 7.259 ± 2.814 | 7.269 ± 2.801 |

*PdG is exploratory: it was present on only 32.9% of daily rows and for 20 of the 42 participants. The same held-out target rows were scored in both conditions.*

![Percent change in participant-equal MAE from median/mode fill](figures/mcphases-hormone-mae-change.png)

*Figure 3. Relative MAE change after GNN imputation is close to zero for estrogen and LH and slightly positive for PdG. The small differences do not demonstrate a useful gain; the PdG estimate is especially uncertain because fewer participants contribute observed targets.*

The outcome is not “the graph works.” It is: **this experiment did not find a meaningful downstream benefit from the GNN imputation**. If the goal is accurate prediction rather than methodological exploration, a simpler fill strategy is currently the more defensible choice.

## What the experiment can and cannot tell us

Several limits are important:

- **Only 42 participants** are available for participant-held-out evaluation. Thousands of rows do not turn into thousands of independent people.
- **Artificial masking is not natural missingness.** A model that reconstructs hidden observed cells may still perform poorly on values people chose not to report.
- **Target coverage varies.** PdG appears in fewer than half of participants; estimates for it should be read cautiously.
- **Device measurements are not lab validation.** LH, estrogen, and PdG here are wearable/device-measured labels, not independently verified ground truth.
- **The graph is a research representation, not a clinical mechanism.** Similarity links summarize visible self-report profiles; they should not be interpreted as biological relationships.
- **No pregnancy labels are used or evaluated.** The project deliberately stays within imputation and a limited device-measured hormone prediction experiment.
- **The architecture is not a claim of novelty by itself.** The contribution is a careful, task-specific graph design, explicit leakage controls, participant-held-out testing, multiple missingness patterns, and honest comparison with simple baselines.

The dataset is credentialed. We did not place the archive, row samples, participant IDs, per-participant predictions, or per-participant metrics in the repository. The companion Colab uses synthetic data only. Do not upload the restricted archive to a hosted notebook; run the actual analysis locally in an authorized environment.

## Reproduce the local experiment

With authorized local access to the PhysioNet archive, the imputation report can be regenerated with:

```bash
python3 mcphases_imputation.py /secure/local/path/mcphases.zip \
  --folds 5 --seed 41 --mask-rate 0.2 --gnn-epochs 35 \
  --embedding-dim 24
```

The downstream hormone experiment, including exploratory PdG, can be run with:

```bash
python3 mcphases_imputation.py /secure/local/path/mcphases.zip \
  --hormone-prediction --include-pdg-exploratory \
  --folds 5 --seed 41 --gnn-epochs 35
```

The outputs are aggregate summaries. Keep the ZIP and any local inventory outputs outside Git. The source implementation requires NumPy; it does not install or require PyG.

### A synthetic-only PyG notebook

The companion [Google Colab notebook](mcphases_graph_imputation_colab.ipynb)
demonstrates the heterogeneous graph schema and masked reconstruction with
generated toy values. It includes no mcPHASES rows or participant information
and is not the notebook that produced the reported results. PyG is installed
inside the notebook; the real credentialed archive is not used there. After
the repository branch is published, it can also be opened in Colab from
[`reports/mcphases_graph_imputation_colab.ipynb`](https://colab.research.google.com/github/juliaisaac/graph-imputation-womens-health/blob/juliaisaac-mcphases-data-inventory/reports/mcphases_graph_imputation_colab.ipynb).

## Takeaway

Graph neural networks make it natural to combine typed measurements, local temporal structure, and similarity-based participant context. But that flexibility is not automatically an advantage. Here, careful split design and masking made the comparison meaningful—and the simple temporal baseline won often. The most useful outcome is a bounded conclusion: in this 42-participant study, the GNN did not establish better imputation or hormone prediction than simpler fills.

For health data, a trustworthy negative result is better than an impressive-looking metric with leakage.

## References

1. Lin, G., Li, J. Y., Kalani, K., Truong, K., & Mariakakis, A. (2026). *mcPHASES: A Dataset of Physiological, Hormonal, and Self-reported Events and Symptoms for Menstrual Health Tracking with Wearables* (version 1.0.1). PhysioNet. [doi:10.13026/ccxq-br61](https://doi.org/10.13026/ccxq-br61).
2. Lin, G., Li, J. Y., Kalani, K., Truong, K., et al. (2026). A longitudinal dataset of physiological, hormonal, metabolic, and self-reported menstrual health data. *Scientific Data, 13*, 411. [doi:10.1038/s41597-026-06805-3](https://www.nature.com/articles/s41597-026-06805-3).
3. Hamilton, W. L., Ying, R., & Leskovec, J. (2017). Inductive representation learning on large graphs. *NeurIPS*. [arXiv:1706.02216](https://arxiv.org/abs/1706.02216).
4. Schlichtkrull, M., Kipf, T. N., Bloem, P., van den Berg, R., Titov, I., & Welling, M. (2018). Modeling relational data with graph convolutional networks. *ESWC*. [arXiv:1703.06103](https://arxiv.org/abs/1703.06103).
5. Fey, M. & Lenssen, J. E. (2019). Fast graph representation learning with PyTorch Geometric. *ICLR Workshop on Representation Learning on Graphs and Manifolds*. [arXiv:1903.02428](https://arxiv.org/abs/1903.02428).
6. PyTorch Geometric. [Heterogeneous graph learning documentation](https://pytorch-geometric.readthedocs.io/en/latest/notes/heterogeneous.html).

**Medium account:** `@juliai`
