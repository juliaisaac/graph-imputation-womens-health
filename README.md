# Pregnancy Prediction
This repo provides source code for paper: [Predicting pregnancy using large-scale data from a women's health tracking mobile application](https://arxiv.org/abs/1812.02222).

## File Descriptions
`main.py`: main entry of models

`data_gen.py`: a synthetic data generator

`demo_on_how_to_run_models.ipynb`: notebook to illustrate how to generate data and run models

`models/`: implementation of different models mentioned in the paper

## Synthetic missing-data and graph-imputation prototype

The original TensorFlow models above are retained. For a reproducible prototype
that runs independently of that legacy stack, install Python 3 and NumPy:

```sh
python3 -m pip install -r requirements-prototype.txt
python3 graph_imputation.py --sweep --patients 600 --missing-rate 0.3 \
  --epochs 80 --model-epochs 20 --seeds 1,2,3 \
  --structure-strengths 0,0.8,1.5
python3 -m unittest discover -s tests
```

The generator keeps the six existing binary daily categories and pregnancy
label. The experiment splits patients before fitting, then independently hides
a configurable fraction of **whole daily reports** by default. When a report
is missing, all six binary values for that day—including zeros—are unknown.
Ground truth is retained separately from the observation mask, so observed
zeros remain distinct from unreported values. The `hide_events` helper also
supports optional `positive_event` masking for event-level dropout experiments.

Each generated patient receives stable latent propensities for sex activity,
emotion-reporting frequency, feature-category preferences, and fertility
susceptibility. Those traits affect daily event rates/categories and the
pregnancy label risk across that patient's cycle. `--structure-strength`
controls their effect from `0` (no latent effect) through `2` (stronger
heterogeneity); the default is `0.8`. This is a deliberately simplified
synthetic assumption: traits are independently sampled, fixed within one
patient-cycle, and are not intended as clinical factors. Generation is seeded,
and `genCycleData(..., return_traits=True)` exposes the sampled traits for
analysis.

The imputer is a learned, self-supervised bipartite graph autoencoder. It
creates one learned node per fit patient and one time-conditioned node per
(day, feature-category) pair; each feature node is the sum of a learned shared
day embedding and category embedding. Observed positive patient-feature values
form graph edges. Patient and feature nodes exchange normalized messages over
these bipartite edges, and a learned inner-product decoder reconstructs
artificially withheld positive values plus sampled observed zeros using binary
cross-entropy. Unknown values never enter message passing or the loss. Dev
observations select the training epoch by observed-entry BCE; dev values do
not update parameters. At inference, new patient nodes combine their visible
event-edge messages with learned states from similar fit-patient neighbors.
Fit patients use leave-one-out neighbors, while dev and test patients connect
only to fit patients. No pregnancy labels enter graph construction or imputer
training.

Evaluation reports hidden-positive recall@K, ranking only hidden cells, and
accuracy, precision, recall, and AUC over all withheld binary values. Imputation
baselines include fit-partition prevalence and zero fill; downstream
classification compares zero-fill, prevalence-fill, graph-imputed, and
fully-observed reference inputs using the repository's actual `main.py`
`--model=LSTM` path. The full command runs a multi-seed sweep (default strengths
0, 0.8, 1.5 and seeds 1, 2, 3), printing every run and per-strength mean/sample
standard deviation for reconstruction metrics and held-out LSTM AUC. Use
`--prediction-model LR` or `--prediction-model BMS` for other repo models.
To reduce runtime while testing the sweep, set smaller `--patients`,
`--epochs`, and `--model-epochs`; `--skip-downstream` omits the LSTM jobs.

This prototype simulates missing completely at random at the day-report level.
It does not model real reporting behavior, uncertainty in event recording,
patient metadata, or the full mcPHASES feature schema. Synthetic results are
only a pipeline sanity check and do **not** establish imputation or pregnancy
prediction performance on mcPHASES. The current workflow generates synthetic
cycles in memory and does not download or require mcPHASES.

### Local mcPHASES inventory and imputation scope

The local-only inventory utility streams CSV members directly from the
credentialed ZIP, without extracting or writing dataset contents:

```sh
python3 mcphases_inventory.py /path/to/mcphases.zip
```

Its JSON output contains schemas, inferred scalar types, row/null/zero counts,
participant and interval totals, day-key coverage, repeated participant-day
rows, and pairwise participant-interval-day overlap. It never outputs row
samples or participant identifiers. Keep the output local; do not commit or
share the dataset or derived inventory. The scanner temporarily holds
participant/day keys in memory to calculate overlap and discards them at exit.
Repeated day-key rows are counted, not deduplicated; they are expected for
high-frequency and session-level tables. Sleep coverage is grouped by
`sleep_start_day_in_study`.

Daily coverage is calculated separately for each participant and study
interval. It reports the observed day range and internal missing-day runs
between the first and last observed day, along with aggregate coverage counts,
percentages, and ranges. A missing day is a day with no row; a present row with
all measurement fields null is counted separately. Explicit zero values remain
observed values. These spans cannot establish leading/trailing omissions or
days outside a participant's actual monitoring window because the exports do
not define a complete expected-day calendar.
The imputation workflow treats explicit nulls as unknown/unobserved, not zero;
the export does not establish whether an individual null means nonresponse or
not applicable.

For `hormones_and_selfreport.csv`, inventory measurement-coverage counts exclude
the derived `phase` field, consistent with the imputation analysis.

On the supplied archive, the inventory found 23 CSVs, 42 participants in the
daily self-report table, and 5,659 hormone/self-report day keys across 62
participant-interval groups. There were 40 absent days inside the observed
spans (40/5,699 day slots; 99.3% coverage), with internal gaps in 7 groups.
Another 197 present rows had every imputation feature null even though the
derived `phase` field was populated. This is why row presence and feature
availability are counted separately. PDG was null in 67.1% of daily rows; LH
and estrogen were null in about 5.7%; most self-report fields were null in
about 41–44%. Three explicit zero values were observed for each of LH and
estrogen.

Representative internal missing-day rates within observed spans were 82/5,616
for steps (1.5%), 85/5,528 for heart rate (1.5%), 463/5,589 for sleep (8.3%;
grouped by sleep-start day), and 354/5,492 for wrist temperature (6.5%).
High-rate tables contain repeated records per participant-day (including 63.1
million heart-rate rows), so these day-key coverage figures are not row counts
or a deduplication claim. The ZIP was scanned in place; none of its contents
were added to this repository.
All 210 pairings among the 21 daily-keyed tables had some shared
participant/interval/day coverage; hormones/self-report and resting heart rate
shared all 5,659 self-report day keys, while steps and distance shared 5,534.

The existing synthetic binary autoencoder is not reused for these mixed
measurements. The mcPHASES implementation below is an imputation-only
participant-held-out reconstruction experiment. It reads only
`hormones_and_selfreport.csv`, which already has one row per
participant/interval/day in this archive; repeated high-rate wearable records
are inventoried but not collapsed into arbitrary daily aggregates.

Run the evaluation against the local credentialed archive:

```sh
python3 mcphases_imputation.py /path/to/mcphases.zip \
  --folds 5 --seed 41 --mask-rate 0.2 --gnn-epochs 35 \
  --embedding-dim 24
```

The command prints aggregate-only Markdown by default. `--format json` provides
the same aggregate summary as JSON. It never writes per-participant predictions,
identifiers, or dataset rows. Do not redirect output into the repository unless
it is the reviewed, aggregate-only project report. Keep the ZIP and any local
inventory output outside Git.

The current model is an inductive, multi-relational GNN, not the earlier
prototype that pooled only feature messages inside each day. It has typed
feature nodes and daily observation nodes; each visible value creates a
feature-to-day message. Consecutive calendar-day nodes are connected within a
participant × study interval, with no edge across a missing day. Daily nodes
pool into a participant node, which aggregates messages from up to five
participant peers selected by visible aggregate feature-profile similarity
(ties at the cutoff are included). A shared encoder and typed output heads are
used; participant IDs are graph keys only,
not learned embeddings or predictive features. Hormones are nonnegative
continuous values transformed with `log1p`; ordered self-report values use
ordinal ranks; flow color is nominal categorical. `phase` is excluded as both
input and target. Continuous heads use MSE, and ordinal/categorical heads use
cross-entropy.

Outer folds hold out whole participants, including all their study intervals.
During training, masked-observed self-supervision excludes artificial targets
from feature edges, participant profiles, and per-epoch normalization. Each
daily node receives a temporal-neighbor aggregate and its peer-updated
participant representation before feature-specific prediction heads. At
inference, each held-out participant can link only to fit participants, never
to other held-out participants; similarities use visible query data and
fit-participant profiles only, with no participant ID embeddings, labels, or
`phase`. The same folds and masks compare the full graph with ablations
removing participant edges, temporal edges, or both graph relations. In
held-out participants, random-cell masking hides 20% of observed cells,
random-day masking hides 20% of observed days, and block masking hides a
contiguous span covering 20% of each participant/interval's observed day
range. Only artificially masked values that were originally observed are
scored; true nulls and absent days are neither converted to zero nor treated as
targets. Continuous metrics are MAE/RMSE, ordinal metrics are rank
MAE/macro-F1/balanced accuracy, and nominal metrics are macro-F1/balanced
accuracy. Metrics are first calculated within participant, then summarized by
participant mean and sample standard deviation; folds do not receive equal
weight if they contain different participant counts.

Documented ordered response labels are mapped using the questionnaire's
severity ordering; rare numeric symptom responses are interpreted on the same
0–5 scale. This is an explicit assumption, and the archive does not provide
complete expected monitoring windows. Scores on masked observed values test
reconstruction under artificial missingness, not naturally unreported values
or clinical utility. There are only 42 participants, sparse PDG observations,
and no documented pregnancy outcome labels. The supplied `phase` field is not
used as a target or predictor.

The completed 5-fold run on the supplied archive contained 42 participants and
5,659 daily rows. Its aggregate metrics compare temporal interpolation and
other simple baselines to the multi-relational GNN and its graph ablations under
random-cell, random-day, and contiguous-block masks. By the per-feature primary
metric (MAE, ordinal MAE, or macro-F1), within-participant temporal interpolation
led 16/17 features under random-cell masking, 17/17 under random-day masking,
and 11/17 under contiguous-block masking. The full GNN did not lead any feature
uniquely; it tied for best on three block-mask features and none of the random
mask features. Individual edge ablations sometimes improved on the feature-only
GNN, but there was no consistent overall gain over simple methods. These are
artificial-mask reconstruction results, not evidence that naturally missing
values can be recovered. See the aggregate-only report at
[`reports/mcphases-imputation-results.md`](reports/mcphases-imputation-results.md)
for per-feature results and variability.
Regenerate that report locally with:

```sh
python3 mcphases_imputation.py "$MCPHASES_ZIP" \
  --folds 5 --seed 41 --mask-rate 0.2 --gnn-epochs 35 \
  --embedding-dim 24 > reports/mcphases-imputation-results.md
```

### Downstream hormone prediction from self-reports

This separate experiment asks whether GNN-imputed self-reported fields improve
prediction of device-measured LH and estrogen. PdG can be added as an explicitly
exploratory target because it has substantially lower daily coverage. This is
not hormone imputation: targets are supervised labels, and wearable-derived
measurements are not independently lab-validated.

Run locally with the same archive and outer split seed:

```sh
python3 mcphases_imputation.py "$MCPHASES_ZIP" --hormone-prediction \
  --include-pdg-exploratory --folds 5 --seed 41 --gnn-epochs 35
```

The GNN architecture is selected inside each outer training fold by three-fold
participant-held-out validation. The small, predeclared search compares 12 vs
24-dimensional embeddings and full, no-participant-edge, no-temporal-edge, and
feature-only message passing (five configurations total). Selection minimizes
the mean of LH and estrogen inner-validation participant-equal MAE ratios
(GNN-imputed versus median/mode-filled inputs). The outer test participants do
not influence architecture choice. Ridge alpha and all regression settings
remain fixed; no broad hyperparameter search is performed.

Regenerate the checked-in aggregate-only report with:

```sh
python3 mcphases_imputation.py "$MCPHASES_ZIP" --hormone-prediction \
  --include-pdg-exploratory --folds 5 --seed 41 --gnn-epochs 35 \
  > reports/mcphases-hormone-prediction-results.md
```

Predictors are exactly the 14 self-report fields (flow volume/color, appetite,
exercise level, and the 10 symptom fields) plus original missingness
indicators. LH, estrogen, PdG, and `phase` are stripped from the predictor-side
records before fitting the GNN; participant identifiers are used only for
participant grouping and graph topology, never as predictor values or learned
embeddings. Whole participants are held out. GNN fitting, fill statistics,
category vocabularies, feature scaling, and supervised ridge regression use
training participants only. The comparison uses the same fixed ridge model and
the exact same held-out rows with observed target values in both conditions:
training-partition median/mode fills plus indicators versus GNN fills for
originally missing self-reports plus the same original indicators. GNN imputed
values replace null inputs only. Ridge fits `log1p`-transformed targets, then
predictions are inverse transformed and scored on the original hormone scale.
There is no target-row filtering by condition, complete-case selection,
or participant model feature. The architecture selection described above uses
inner training-participant folds; no outer held-out target labels participate
in tuning.

The tuned supplied-archive evaluation compares the selected architecture from
each outer fold to median/mode fill. PdG does not influence architecture
selection, which remains based on LH and estrogen, and its result is exploratory
because it is observed in only 1,864 of 5,659 daily rows (32.9%) and for 20 of
42 participants (47.6%). For PdG, participant-equal MAE was 4.761 ± 1.974 with
median/mode fill and 4.786 ± 1.968 with GNN imputation; RMSE was 7.259 ± 2.814
and 7.269 ± 2.801, respectively. These results show no improvement, and the
limited participant coverage makes this exploratory estimate especially
uncertain. See
[`reports/mcphases-hormone-prediction-results.md`](reports/mcphases-hormone-prediction-results.md)
for selected architecture counts, target coverage, and aggregate metrics. This
small, 42-participant study does not establish a useful or reliable improvement,
clinical prediction, causal association, lab validity, or recovery of naturally
missing inputs.

### Example multi-seed report

The following report was produced with 600 synthetic patients per run, 30%
whole-day MCAR dropout, 40 GAE epochs maximum, 10 downstream LSTM epochs, and
seeds 11, 23, and 37 at each structure strength. Values are mean ± sample
standard deviation across the three held-out test runs. Recall@K ranks only
withheld candidate cells, with K equal to the number of hidden positive cells;
binary reconstruction AUC/accuracy use all withheld cells. The downstream
column order is zero-fill / prevalence-fill / GAE-imputed / fully observed.

| Structure strength | GAE recall@K | Prevalence recall@K | GAE hidden-cell AUC | GAE hidden-cell accuracy |
|---:|---:|---:|---:|---:|
| 0.0 | 0.108 ± 0.011 | 0.112 ± 0.011 | 0.529 ± 0.011 | 0.882 ± 0.032 |
| 0.8 | 0.200 ± 0.016 | 0.147 ± 0.010 | 0.611 ± 0.016 | 0.859 ± 0.044 |
| 1.5 | 0.330 ± 0.021 | 0.169 ± 0.007 | 0.711 ± 0.016 | 0.850 ± 0.035 |

| Structure strength | LSTM test AUC: zero / prevalence / GAE / fully observed |
|---:|---:|
| 0.0 | 0.747 ± 0.021 / 0.741 ± 0.096 / 0.740 ± 0.078 / 0.874 ± 0.041 |
| 0.8 | 0.816 ± 0.021 / 0.823 ± 0.033 / 0.837 ± 0.022 / 0.864 ± 0.031 |
| 1.5 | 0.873 ± 0.021 / 0.874 ± 0.030 / 0.863 ± 0.012 / 0.903 ± 0.009 |

These are small simulator runs, not evidence that the GAE will perform similarly
on real patients. The accuracy values are also affected by the sparse positive
rate, so hidden-cell AUC and recall@K are more informative reconstruction
comparisons. The GAE improves over prevalence ranking as simulated patient
structure increases, but its downstream LSTM AUC does not beat both fill
baselines at every strength. The fully-observed condition is a reference, not a
deployable missing-data method.

The NumPy-only imputation workflow runs without TensorFlow. The downstream
repo-model comparison uses TensorFlow and the actual `main.py` entry point.
This repository was written against TensorFlow 1.x APIs (`tf.app.flags`,
sessions, `tf.nn.rnn_cell`, and `tf.contrib`) which are absent from modern
TensorFlow. `legacy_tf.py` supplies the small TF1 compatibility surface used by
these models, and `requirements-repo-models-legacy.txt` pins a tested
macOS-arm64 TensorFlow build (`tensorflow-macos==2.12.0`) plus scikit-learn.
Install that file to run the four actual LSTM training/evaluation jobs:

```sh
python3 -m pip install -r requirements-repo-models-legacy.txt
python3 graph_imputation.py --patients 600 --missing-rate 0.3 --epochs 80 \
  --model-epochs 20 --prediction-model LSTM
```

TensorFlow model execution is substantially slower than the NumPy imputation
stage. If TensorFlow is missing or the legacy entry point fails, the command
still reports imputation results and sets `pregnancy_prediction.status` to
`unavailable` with the requested model and runtime error; it never substitutes
a different classifier. Use `--skip-downstream` for imputation-only runs.


## Time-aware residual graph imputation (mcPHASES)

`temporal_graph_imputer.py` and `temporal_graph_experiments.py` replace the
NumPy `HeterogeneousGraphImputer` from the
`juliaisaac-mcphases-data-inventory` branch. They reuse that branch's loader,
masks, folds and baselines (`mcphases_imputation.py` and
`mcphases_inventory.py`). The earlier model lost to simple interpolation, for
reasons that are design problems rather than evidence against graph methods:

- It was trained only on random-cell masks but evaluated on whole-day and
  block masks.
- Its temporal edges reached only the adjacent day.
- Ordered responses were decoded by arg-max.
- Participants were aligned by study day rather than by cycle.

The new model:

| Component | What it does |
|---|---|
| Day nodes with an interpolation prior | Each day sees the within-participant interpolation estimate and the distance to the nearest visible value on each side. Heads predict a **correction**, initialised to zero, so an untrained model *is* interpolation. |
| Prior selection | With the interpolation prior, the model can stay anchored to interpolation across long gaps. By default (`use_interpolation="auto"`) each fit trains a candidate with and without the prior, on the same inner split and mask sequence, and keeps the lower inner-validation loss. The choice per fold is printed in the report. |
| Temporal attention | Links every observed day within ±7 days of the same participant/interval, with signed-gap edge features. Two layers, so information crosses masked blocks. |
| Cycle prototypes | Menses onsets are estimated from visible flow (rank >= Light after >= 10 days without bleeding). Days link to population nodes for "days since onset" and "days until next onset", averaged over reference (fit) participants only. |
| Day–feature bipartite edges | GRAPE-style: each visible value is an edge to a typed feature node. Feature nodes aggregate reference rows only. |
| Typed heads | Continuous: log1p z-score with Huber loss. Ordinal: cumulative logits, decoded as the predictive median. Flow colour: softmax over the interpolated class plus a correction. |
| Training | Each Adam step treats ~30% of training participants as masked queries (random-cell, random-day or contiguous-block masks at 10–40%) and the rest as fully visible references, which is the inference setting. Early stopping uses inner held-out training participants. |

Hidden values never enter inputs, edges, interpolation, cycle estimates or
prototypes, and held-out participants never influence each other. Both
properties are checked in `tests/test_temporal_graph_imputer.py`.

Setup (CPU is enough):

```sh
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-temporal-graph.txt   # Windows
```

Run against the local credentialed archive. Output is aggregate-only Markdown;
`--format json` is also available.

```sh
python temporal_graph_experiments.py --archive /path/to/mcphases.zip --experiment imputation
python temporal_graph_experiments.py --archive /path/to/mcphases.zip --experiment surge
```

Add `--synthetic` instead of `--archive` for a pipeline check on
cycle-structured synthetic data. `--no-branch-gnn` skips the slow NumPy
baseline.

**Experiment 1: masked reconstruction.** This uses the same outer folds and
masks as `mcphases_imputation.run_cross_validation`. It compares median/mode,
within-participant interpolation, the previous NumPy GNN, the new model and
three ablations: no cycle prototypes, no temporal edges, and no interpolation
prior. The full model and the first two ablations select the prior
automatically; the last forces it off. Each method is compared with interpolation
per participant, reported as a paired improvement with a participant bootstrap 95% 
CI and a sign-flip permutation p-value.

**Experiment 2: LH-surge-day detection.** The label is device LH >= 2.5x the
participant/interval median LH, on days with LH observed. A bidirectional LSTM
(3 seeds averaged) sees only the 14 self-report fields, the original
missingness flags and day gaps. The imputer for this task is fit without
hormones. Inputs are filled by median/mode, interpolation or the graph imputer.
Results are reported overall, for days whose self-reports were naturally all
missing, and after an extra contiguous 20% self-report block is hidden in
held-out participants. The AUROC difference versus median/mode fill comes with
a participant bootstrap CI. The task is retrospective (uses both past and
future days).

## Citation

If you use this work, please cite:

Bo Liu, Shuyang Shi, Yongshang Wu, Daniel Thomas, Laura Symul, Emma Pierson and Jure Leskovec. "Predicting pregnancy using large-scale data from a women's health tracking mobile application". WWW 2019.
