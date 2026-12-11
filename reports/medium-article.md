# When a Health Log Has Gaps, Should We Reach for a Graph Neural Network?

### A participant-held-out comparison of a time-aware residual graph imputer, the original multi-relational GNN, and simple baselines

**By Julia Isaac, Zoe Brickley, and Ashley Vincent as part of the Stanford CS224W course project.**

> **Scope and data note:** This is a research prototype, not a medical tool. mcPHASES is a credentialed PhysioNet dataset. The archive, row-level derivatives, and participant-level outputs remain on an authorized local machine; they are not included here or in the synthetic Colab notebook. The reported hormone measurements are device-recorded, not independently lab-validated.

Health-tracking data are often irregular by design. A person may log symptoms on some days but not others; a wearable may miss a reading; a day may be absent from a table altogether. Those situations are not interchangeable. An explicit null means a row exists but a field has no recorded value. An absent day is a gap in the calendar. Neither means “zero symptoms.”

This project asks two bounded questions. First: can a model reconstruct values that were recorded and then deliberately hidden? Second, in a separate downstream analysis, does filling missing self-reports help predict observed device-measured hormone values?

The long-run reconstruction comparison evaluates two graph designs and two simple baselines in three repeated five-fold participant-held-out runs. The time-aware residual graph wins most often on whole-day masks and generally beats the original graph, while interpolation remains nearly tied with it on random-cell masks. All 15 time-aware fits stop by validation patience before the 1,200-step cap; this improves the training-budget evidence but does not establish generalization beyond these 42 participants.

The downstream hormone-prediction numbers later in this article come from a separate earlier analysis; they were not rerun as part of this longer reconstruction experiment. A separate downstream check of the time-aware model, LH-surge detection from filled self-reports, found no clear benefit over simple fills.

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

We call the original multi-relational participant/day GNN **Model 1** and the time-aware residual graph imputer **Model 2**. The comparison is between two complete imputation systems, not a controlled experiment that changes only one graph edge. Both use the same 17 input fields and typed targets, but they encode context, form decoder heads, optimize different losses, and regularize training differently.

| Design choice | Model 1: original multi-relational participant/day GNN | Model 2: time-aware residual graph imputer |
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

The contribution is this task-specific combination and leakage-controlled evaluation, not a claim that temporal attention, graph imputation, or interpolation are new individually. We compare it with a peer-message GNN and simple baselines, and keep the interpretation at the system level because several design choices change together.

The companion PyG notebook is a synthetic teaching translation—not the source of either model's mcPHASES results. It now separates training, validation, and test participants; selects the checkpoint using validation loss only; and reports test scores once after selection. The masked-cell targets are shared across its graph ablations, and an invariant check verifies that perturbing hidden labels does not change graph inputs or edges.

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

**Training-mask example.** This excerpt is used after the notebook creates `visible`, `train_targets`, `validation_targets`, `graph`, and the target indices. The graph and preprocessing use visible values only; hidden labels are consulted only for training loss, validation-based checkpoint selection, or final scoring.

```python
model = ToyHeteroImputer(graph.metadata(), NUM_FEATURES)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
best_state, best_validation, stale_checks = None, float("inf"), 0

for epoch in range(1, 201):
    model.train()
    optimizer.zero_grad()
    prediction = model(graph)
    train_loss = F.mse_loss(
        prediction[train_target_ids],
        scaled_target_values[train_target_ids],
    )
    train_loss.backward()
    optimizer.step()
    if epoch % 10 == 0:
        model.eval()
        with torch.no_grad():
            validation_prediction = model(graph)
            validation_loss = F.mse_loss(
                validation_prediction[validation_target_ids],
                scaled_target_values[validation_target_ids],
            ).item()
        if validation_loss < best_validation:
            best_validation = validation_loss
            best_state = {
                key: value.detach().clone()
                for key, value in model.state_dict().items()
            }
            stale_checks = 0
        else:
            stale_checks += 1
            if stale_checks >= 8:
                break

model.load_state_dict(best_state)
model.eval()
with torch.no_grad():
    heldout_prediction = model(graph)[query_target_ids]
```

MSE is appropriate here only because the notebook’s toy fields are continuous. The research implementation uses output heads and losses appropriate to continuous, ordinal, and categorical features. A target mask is sampled only from originally observed values; natural nulls are neither changed to zero nor turned into labels. The test participants do not affect gradient updates or checkpoint selection.

## Evaluation: hold out people, then hide observed values

The long-run experiment evaluates **reconstruction only**. It uses all 5,659 daily rows and all 17 reconstruction fields. Each run uses five participant-grouped folds, keeping every interval for one participant together. Three complete runs use seeds 41, 53, and 67. Within each seed, all methods receive the same held-out participants and the exact same artificially hidden target cells for each mask pattern; folds and masks vary across seeds.

The run tests three patterns at a 20% rate: independent observed cells (`random_cell`), selected whole days (`random_day`), and contiguous calendar blocks (`contiguous_day_block`). A naturally null value is never a label. The outer-test target is hidden from every model before inference and is never used to fit statistics, vocabularies, graph parameters, or model settings. The temporal model's inner-validation targets are used only for early stopping and interpolation-prior selection; that split is drawn from outer-training participants, and its preprocessing is fit on inner-training participants only. The older model's participant profiles use outer-training participants only.

Across the three runs, the evaluation scores 35,112 random-cell targets, 34,920 random-day targets, and 36,115 contiguous-block targets. These are repeated masked targets on the same 42 participants, not 106,147 independent observations.


| Model | Training and selection settings |
|---|---|
| Model 1: original multi-relational GNN | 24-dimensional embeddings; 200 fixed training epochs; each epoch uses random-cell masks over 20% of observed fit cells for self-supervision; learning rate 0.01. No test-based selection or early stopping. Fit-only masked loss is logged as a convergence diagnostic. |
| Model 2: time-aware residual graph | 48 hidden units; Adam at 0.003; up to 1,200 optimizer steps. Each step queries about 30% of training participants and masks 10–40% of their observed cells using the three patterns. A participant-held-out 20% inner split evaluates every 10 steps; patience is 8 checks. The interpolation prior is selected on that same inner validation set. |

The two systems use different typed losses, as described above; raw training losses are therefore not comparable across architectures. The fixed-epoch GNN has no validation-based checkpoint selection. The time-aware model's validation-selected candidate uses the interpolation prior in all 15 outer-fold fits. Its best validation steps range from 390 to 850, and the fits stop between 470 and 930 steps—every one before the 1,200-step cap. This suggests the cap is no longer binding under this setup, but early stopping on one inner split does not prove convergence. For the original GNN, fit-only masked loss fell 40.5–45.6% across the 15 fits (median reduction 42.7%); that training diagnostic does not establish generalization or a validation plateau.

The reference baselines are fit-participant median/mode and within-participant temporal interpolation. Continuous fields use MAE, ordinal fields use ordinal MAE, and nominal fields use macro-F1 as the primary feature-level metric; balanced accuracy is also computed. Each participant contributes one metric per feature, so longer logs do not dominate. Feature metrics are first averaged across participants within each seed; the example table below reports the mean and sample SD of those three seed-level means, not a confidence interval.

![Four-step participant-held-out evaluation protocol](figures/mcphases-validation.png)

*Figure 2. Split people first, then mask observed values. Fit preprocessing and model parameters on training participants; infer from visible held-out inputs; and score only artificially hidden values that were observed in the source. Imputer selection uses only an inner split of outer-training participants.*

### Results: the time-aware design beats the original GNN more often

The table counts the best primary metric for each feature in each seed: 17 features × 3 seeds = 51 feature-seed comparisons per mask. Lower error is better for MAE and ordinal MAE; higher is better for macro-F1.

| Mask pattern | Model 2: time-aware residual graph | Model 1: original participant/day GNN | Within-person interpolation | Training median/mode |
|---|---:|---:|---:|---:|
| Random cell | 25 / 51 | 2 / 51 | 24 / 51 | 0 / 51 |
| Random day | 32 / 51 | 0 / 51 | 19 / 51 | 0 / 51 |
| Contiguous day block | 33 / 51 | 4 / 51 | 8 / 51 | 6 / 51 |

In direct feature-by-feature comparisons between the two graph models, the time-aware model had the better primary metric on 49/51 random-cell comparisons, all 51 random-day comparisons, and 44/51 contiguous-block comparisons. The original model still won on some fields, particularly under block masking; neither architecture wins every target. The time-aware model's interpolation prior is a meaningful part of the design, not an optional flourish: validation selected it in all 15 outer-fold fits.

![Feature-level primary-metric wins across three participant-held-out seeds and three masking patterns](figures/mcphases-multiseed-feature-wins.png)

*Figure 3. Each bar counts the best method for each of 17 features across three seeds (51 comparisons per mask); the exact counts are in the adjacent table. The chart summarizes wins, not effect sizes or statistical significance. Feature types retain their appropriate primary metrics.*

For a scale-specific example, the following are the mean ± SD across three seed-level, participant-equal MAEs for random-day masking, in native device units:

| Feature | Model 2: time-aware residual graph | Model 1: original participant/day GNN | Within-person interpolation | Training median/mode |
|---|---:|---:|---:|---:|
| LH | 2.598 ± 0.154 | 2.848 ± 0.122 | 2.942 ± 0.066 | 3.312 ± 0.239 |
| Estrogen | 50.484 ± 0.551 | 57.393 ± 1.106 | 52.266 ± 1.098 | 69.061 ± 0.794 |
| PdG, exploratory | 3.560 ± 0.367 | 3.931 ± 0.367 | 3.787 ± 0.373 | 5.243 ± 0.432 |

These examples show both the opportunity and the caution. Under random-day masking, the time-aware system has lower mean MAE than the original GNN and interpolation on all three continuous hormone fields; PdG remains exploratory and sparse. In the 51 feature-seed comparisons, interpolation is still best on 24 random-cell and 19 random-day outcomes. Keep interpolation as the baseline to beat rather than claiming a universal graph win. The ± values above describe variation across the three seed-level means, not participant-level uncertainty or a formal inferential interval.

These are descriptive participant-held-out results on the same 42 people across three split/mask seeds, not an external validation cohort or a significance test. Because the encoders, losses, and regularization differ, the observed advantage belongs to the complete time-aware residual system; it does not isolate a causal benefit from temporal attention alone.

## Does Model 2's filling help detect LH surges?

Better reconstruction does not guarantee more useful filled values, so we tested Model 2 on a downstream task. A day is labelled an LH-surge day when device LH is at least 2.5 times the participant's median LH for that interval. A bidirectional LSTM (three seeds averaged) reads each participant's sequence of self-reports, original missingness flags and day gaps, and scores every day; hormones are never inputs. The self-reports are filled by median/mode, interpolation or Model 2, and each fill is scored as logged and after hiding an extra contiguous 20% block of self-reports in held-out participants. This run uses five participant-held-out folds with seed 41: 42 participants, 5,339 scored days and 397 surge days. Validation kept Model 2's interpolation prior in all five folds.

| Days scored | Median/mode | Interpolation | Model 2 |
|---|---:|---:|---:|
| All days, as logged | 0.688 | 0.699 | 0.694 |
| All days, extra block hidden | 0.650 | 0.666 | 0.662 |
| Days inside the extra block (58 surge days) | 0.630 | 0.590 | 0.595 |
| Days with no self-report (as logged) | 0.504 | 0.527 | 0.508 |

*Table: AUROC for surge-day detection; 0.5 is chance.*

Compared with median/mode, Model 2 changed AUROC by +0.005 (participant bootstrap 95% CI −0.016 to +0.025) as logged and by +0.012 (−0.012 to +0.035) with the extra block hidden; interpolation changed it by +0.011 (−0.011 to +0.032) and +0.015 (−0.008 to +0.040). No fill clearly helps. Self-reports carry a modest surge signal (AUROC about 0.69), and on days with no self-report every fill is close to chance: filling a gap does not recover the symptom changes around a surge. Inside the hidden block, the plain median/mode fill scores highest, possibly because smoothed fills blur those changes, but with 58 surge days that difference is not reliable. Device-measured LH defines the label, so this is not a clinical ovulation test.

## Separate earlier analysis: does GNN-imputed self-report help predict hormone values?

This downstream study is distinct from the three-seed reconstruction run above and was not rerun here. **Matched-row hormone prediction.** The predictor contains the 14 requested self-report fields—flow volume/color, appetite, exercise level, headaches, cramps, sore breasts, fatigue, sleep issue, mood swing, stress, food cravings, indigestion, and bloating—plus original missingness indicators. Hormone columns and `phase` are stripped before imputer fitting and predictor construction. No participant ID enters the model.

The supervised ridge model and preprocessing are the same in both conditions. Fills and GNN parameters are learned on training-participant self-reports only; held-out participants contribute visible self-reports for inductive inference. Each condition is scored on exactly the same held-out rows where its target hormone was observed. Architecture selection takes place inside each outer training fold using three-fold participant-held-out validation over five fixed graph configurations. The selection objective uses LH and estrogen only; PdG cannot influence selection.

Here are the participant-equal mean ± SD errors on the original device-measured scale:

- **Estrogen:** on the same 5,338 held-out values, median/mode fill gave MAE 70.72 ± 40.96 and RMSE 100.34 ± 54.94. GNN-imputed self-reports gave MAE 70.72 ± 40.80 and RMSE 100.25 ± 54.78.
- **LH:** on the same 5,339 held-out values, median/mode fill gave MAE 3.392 ± 1.387 and RMSE 6.768 ± 3.246. GNN imputation gave MAE 3.388 ± 1.401 and RMSE 6.768 ± 3.255.
- **PdG, exploratory:** on the same 1,864 held-out values, median/mode fill gave MAE 4.761 ± 1.974 and RMSE 7.259 ± 2.814. GNN imputation gave MAE 4.786 ± 1.968 and RMSE 7.269 ± 2.801. PdG appeared on 32.9% of daily rows and for 20 of the 42 participants.

These are device-measured values, not independently lab-validated hormone concentrations. The very small LH and estrogen differences do not establish a useful gain, and PdG’s lower coverage makes its result especially uncertain.

### Earlier ablation: the original participant/day GNN

The figure below comes from a separate earlier five-fold run of the original multi-relational model, not the longer time-aware comparison above. It shows why the earlier architecture is not a universal winner: the best choice changes by hormone, and the graph ablations do not produce one consistent pattern. The complete aggregate results and protocol are in the [earlier imputation report](mcphases-imputation-results.md).

![Participant-equal MAE for original graph ablations under contiguous-day-block masking](figures/mcphases-ablation-comparison.png)

*Figure 4. Original participant/day GNN and ablation results for three device-measured hormone fields under contiguous-day-block masking. Cells show participant-equal mean ± SD MAE; lower is better. Color ranks methods within each hormone, not across hormones. PdG is exploratory (20 participants). This is separate from the time-aware evaluation above.*

![Percent change in participant-equal MAE from median/mode fill](figures/mcphases-hormone-mae-change.png)

*Figure 5. Relative mean participant-equal MAE change after GNN imputation. Values close to zero for estrogen and LH indicate negligible changes; PdG is slightly worse and exploratory. This is a descriptive visualization, not a significance test.*

## What we learned—and what we did not

The measured choice is not “graph or no graph.” Among the two graph designs, the time-aware residual model is the more promising candidate: it beats the original participant-peer GNN on most feature-level comparisons, and its cycle-aware temporal design fits the structure of repeated daily records. But interpolation remains best on many random-cell and random-day tasks, and it is simpler to explain and maintain. For routine reconstruction, keep interpolation as the baseline and require an independently validated gain before adopting either graph model. If the task warrants a learned graph, investigate the time-aware residual design before the original peer-message architecture.

Important limits shape that recommendation:

- **Small independent sample:** the dataset has 42 participants, not 5,659 independent people. Repeated folds and three seeds reuse the same cohort; they are not a clinical validation cohort.
- **Artificial versus natural missingness:** the scores measure reconstruction of observed values after masking; they do not establish recovery of values that were never reported.
- **Training budget:** all 15 time-aware fits stopped by validation patience before the 1,200-step cap, with best points between steps 390 and 850. The original model's fit-only loss declined over 200 epochs, but it has no validation-based stopping. These diagnostics are reassuring about the chosen budget, not proof of convergence or generalization.
- **Different objectives:** the models use different decoder heads, losses, and regularization, so this is a comparison of complete systems, not an isolated test of one graph relation.
- **Uneven coverage and target validity:** PdG has limited coverage and all hormone targets are device-measured, not lab-confirmed ground truth.
- **No downstream gain shown:** in the LH-surge check, no fill (Model 2, interpolation or median/mode) clearly beat another.
- **No pregnancy prediction:** no pregnancy outcomes were used, inferred, or predicted.

The result is a measured preference for the time-aware graph over the original peer GNN, paired with a conservative operational recommendation: keep simple interpolation as the baseline until the advantage survives a larger, independent participant sample and an external validation study.

## Reproduce safely

**Local reproduction.** The long-run reconstruction comparison processes the credentialed archive locally and emits aggregate results only:

```bash
for seed in 41 53 67; do
  python3 temporal_graph_experiments.py --archive /secure/local/path/mcphases.zip \
    --experiment imputation --folds 5 --seed "$seed" --mask-rate 0.2 \
    --max-steps 1200 --hidden 48 --branch-epochs 200 \
    --variants temporal_graph --format markdown
done
```

The LH-surge check uses:

```bash
python3 temporal_graph_experiments.py --archive /secure/local/path/mcphases.zip \
  --experiment surge --folds 5 --seed 41 --format markdown
```

The separate, earlier hormone-prediction comparison, including exploratory PdG, uses:

```bash
python3 mcphases_imputation.py /secure/local/path/mcphases.zip \
  --hormone-prediction --include-pdg-exploratory \
  --folds 5 --seed 41 --gnn-epochs 35
```

The reconstruction runner uses NumPy and PyTorch; neither experiment requires PyG. Keep the ZIP, inventories, logs, and per-participant outputs outside Git.

The [Model 1 and Model 2 Colab notebook](https://colab.research.google.com/drive/1ssEPHGiVk4xJgQ0rEjFHksC7HdoTvXlv?usp=sharing) walks through both models on synthetic data: it fits Model 1, builds Model 2's graph step by step (interpolation prior, temporal edges, cycle prototypes), checks that an untrained Model 2 reproduces interpolation, and runs both experiments. It never reads the restricted archive.

A second [synthetic-only PyG notebook](https://colab.research.google.com/github/juliaisaac/graph-imputation-womens-health/blob/main/reports/mcphases_graph_imputation_colab.ipynb) demonstrates the PyG graph, missing-calendar-day edge checks, hidden-target leakage assertions, participant-grouped validation-based early stopping, a matched train-only baseline, and participant/temporal edge ablations. It creates toy values in memory and never reads the restricted archive. Its saved outputs are a code demonstration, not an mcPHASES result.

## References

**References.**

1. Lin, G., Li, J. Y., Kalani, K., Truong, K., & Mariakakis, A. (2026). *mcPHASES: A Dataset of Physiological, Hormonal, and Self-reported Events and Symptoms for Menstrual Health Tracking with Wearables* (version 1.0.1). PhysioNet. [doi:10.13026/ccxq-br61](https://doi.org/10.13026/ccxq-br61).
2. Lin, G., Li, J. Y., Kalani, K., Truong, K., et al. (2026). A longitudinal dataset of physiological, hormonal, metabolic, and self-reported menstrual health data. *Scientific Data, 13*, 411. [doi:10.1038/s41597-026-06805-3](https://www.nature.com/articles/s41597-026-06805-3).
3. Hamilton, W. L., Ying, R., & Leskovec, J. (2017). Inductive representation learning on large graphs. *NeurIPS*. [arXiv:1706.02216](https://arxiv.org/abs/1706.02216).
4. Schlichtkrull, M., Kipf, T. N., Bloem, P., van den Berg, R., Titov, I., & Welling, M. (2018). Modeling relational data with graph convolutional networks. *ESWC*. [arXiv:1703.06103](https://arxiv.org/abs/1703.06103).
5. Fey, M. & Lenssen, J. E. (2019). Fast graph representation learning with PyTorch Geometric. *ICLR Workshop on Representation Learning on Graphs and Manifolds*. [arXiv:1903.02428](https://arxiv.org/abs/1903.02428).
6. PyTorch Geometric. [Heterogeneous graph learning documentation](https://pytorch-geometric.readthedocs.io/en/latest/notes/heterogeneous.html).

**Medium account:** `@juliai`
