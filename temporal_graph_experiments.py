#!/usr/bin/env python3
"""Experiments for the time-aware graph imputer (participant-held-out).

1. ``imputation``: reconstruction of artificially masked observed values under
   random-cell, random-day and contiguous-block masks (same folds and masks as
   ``mcphases_imputation.run_cross_validation``). Each method is compared with
   within-participant interpolation per participant: bootstrap 95% CI and
   sign-flip permutation p-value.
2. ``surge``: retrospective LH-surge-day detection from self-reports only with
   a bidirectional LSTM. Inputs are filled with median/mode, interpolation or
   the graph imputer, plus original missingness flags; scored as observed and
   after an extra contiguous self-report block is hidden.

``--synthetic`` runs a pipeline check without the credentialed archive.
Output is aggregate-only.
"""
import argparse
import json
import math
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mcphases_imputation import (
    HeterogeneousGraphImputer, MASK_PATTERNS, NOMINAL_FEATURES, SELF_REPORT_FIELDS,
    SELF_REPORT_INPUT_FIELDS, _feature_type, _folds, _global_prediction, _group_rows,
    _participant_metrics, _temporal_prediction, load_daily_data, make_mask,
)
from temporal_graph_imputer import FeatureCodec, TemporalGraphImputer, group_structure, interpolate


GRAPH_VARIANTS = {
    "temporal_graph": {},
    "temporal_graph_no_cycle": {"use_cycle": False},
    "temporal_graph_no_temporal": {"use_temporal": False},
    "temporal_graph_no_interpolation_prior": {"use_interpolation": False},
}
REFERENCE_METHOD = "within_participant_temporal"
SURGE_RATIO = 2.5
SURGE_MIN_LH_DAYS = 5


def synthetic_rows(participants=30, seed=0, intervals=2, days_per_interval=75):
    """Cycle-structured synthetic records with whole-day self-report gaps (checks only)."""
    rng = np.random.default_rng(seed)
    rows = []
    for participant in range(participants):
        cycle_length = int(np.clip(rng.normal(28, 2), 23, 35))
        baseline_lh = rng.lognormal(1.2, 0.3)
        symptom_bias = rng.normal(0, 0.6)
        has_pdg = rng.random() < 0.5
        offset = int(rng.integers(cycle_length))
        for interval in range(intervals):
            start = 1 + interval * 365
            missing = False
            for day in range(start, start + days_per_interval):
                if rng.random() < 0.01:
                    continue  # absent row
                cycle_day = (day + offset) % cycle_length
                distance = cycle_day - (cycle_length - 14)  # days from ovulation
                luteal, menses = distance > 0, cycle_day < 5
                lh = baseline_lh * (1 + 6 * math.exp(-(distance ** 2) / 1.5))
                estrogen = 60 + 140 * math.exp(-((distance + 2) ** 2) / 8) + 50 * luteal
                pdg = 1 + (12 * math.exp(-((distance - 7) ** 2) / 18) if luteal else 0)
                values = {feature: None for feature in SELF_REPORT_FIELDS}
                if rng.random() > 0.05:
                    values["lh"] = float(max(0.0, lh * rng.lognormal(0, 0.25)))
                    values["estrogen"] = float(max(0.0, estrogen * rng.lognormal(0, 0.2)))
                if has_pdg and rng.random() > 0.3:
                    values["pdg"] = float(max(0.0, pdg * rng.lognormal(0, 0.3)))
                missing = rng.random() < (0.7 if missing else 0.3)
                if not missing:
                    flow = (int(np.clip(round(4 - abs(cycle_day - 1.5) + rng.normal(0, 0.7)), 1, 7))
                            if menses else 0)
                    values["flow_volume"] = flow
                    values["flow_color"] = ("Not at all" if flow == 0
                                            else "Bright Red" if cycle_day < 3 else "Dark Red")
                    levels = {
                        "cramps": 3.0 if menses else 0.5,
                        "sorebreasts": 2.5 if luteal and distance > 3 else 0.3,
                        "moodswing": 2.0 if cycle_length - cycle_day <= 4 else 0.5,
                        "bloating": 2.0 if luteal or menses else 0.6,
                        "fatigue": 2.0 if menses else 1.0,
                        "headaches": 0.8, "sleepissue": 1.0, "stress": 1.5,
                        "foodcravings": 2.0 if luteal else 0.7, "indigestion": 0.6,
                        "appetite": 2.5 if luteal else 2.0, "exerciselevel": 2.0,
                    }
                    for name, level in levels.items():
                        values[name] = int(np.clip(round(level + symptom_bias + rng.normal(0, 0.8)), 0, 5))
                rows.append({"participant": f"synthetic-{participant:03d}",
                             "interval": f"Interval {interval + 1}", "day": day, "values": values})
    rows.sort(key=lambda row: (row["participant"], row["interval"], row["day"]))
    return {"rows": rows, "participant_count": participants, "row_count": len(rows)}


def paired_comparison(differences, seed=0, resamples=2000):
    """Mean improvement, participant bootstrap 95% CI and sign-flip p-value."""
    differences = np.asarray(differences, dtype=np.float64)
    if len(differences) == 0:
        return None
    rng = np.random.default_rng(seed)
    mean = float(differences.mean())
    if len(differences) == 1:
        return {"mean": mean, "ci_low": mean, "ci_high": mean, "p_value": 1.0, "n": 1}
    boot = rng.choice(differences, size=(resamples, len(differences)), replace=True).mean(axis=1)
    signs = rng.choice((-1.0, 1.0), size=(resamples, len(differences)))
    null = np.abs((signs * differences).mean(axis=1))
    return {
        "mean": mean,
        "ci_low": float(np.percentile(boot, 2.5)),
        "ci_high": float(np.percentile(boot, 97.5)),
        "p_value": float((1 + np.sum(null >= abs(mean) - 1e-12)) / (resamples + 1)),
        "n": int(len(differences)),
    }


def roc_auc(labels, scores):
    """Mann-Whitney AUROC with tied scores given their average rank."""
    labels = np.asarray(labels, dtype=bool)
    positives, negatives = labels.sum(), (~labels).sum()
    if positives == 0 or negatives == 0:
        return None
    _, inverse, counts = np.unique(np.asarray(scores, dtype=np.float64),
                                   return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2.0)[inverse]
    return float((ranks[labels].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def average_precision(labels, scores):
    labels = np.asarray(labels, dtype=bool)
    if labels.sum() == 0:
        return None
    hits = labels[np.argsort(-np.asarray(scores, dtype=np.float64), kind="mergesort")]
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float(precision[hits].mean())


def _table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|---" * len(header) + "|"]
    return lines + ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]


# -- Experiment 1: masked reconstruction ---------------------------------------
def run_imputation_cv(
    dataset, folds=5, seed=41, mask_rate=0.2, max_steps=400, hidden=48,
    include_branch_gnn=True, variants=tuple(GRAPH_VARIANTS), log=None, branch_epochs=35,
):
    rows = dataset["rows"]
    test_folds = _folds(sorted({row["participant"] for row in rows}), folds, seed)
    all_groups = _group_rows(rows)
    methods = ["training_median_mode", REFERENCE_METHOD, *variants]
    methods += ["branch_heterogeneous_gnn"] if include_branch_gnn else []
    records = {p: {m: defaultdict(list) for m in methods} for p in MASK_PATTERNS}
    training = defaultdict(list)
    branch_training = []

    for fold_number, test_participants in enumerate(test_folds):
        started = time.time()
        fit_rows = [row for row in rows if row["participant"] not in test_participants]
        test_indices = [i for i, row in enumerate(rows) if row["participant"] in test_participants]
        test_rows = [rows[i] for i in test_indices]
        local_of = {index: local for local, index in enumerate(test_indices)}
        test_groups = {g: [i for i in ix if i in local_of] for g, ix in all_groups.items()}
        models = {}
        for name in variants:
            model = models[name] = TemporalGraphImputer(
                hidden=hidden, max_steps=max_steps, seed=seed + fold_number, **GRAPH_VARIANTS[name],
            ).fit(fit_rows)
            validation_history = model.history
            training[name].append({
                "steps": validation_history[-1][0] if validation_history else 0,
                "best_validation_step": (
                    min(validation_history, key=lambda record: record[2])[0]
                    if validation_history else 0
                ),
                "final_validation_loss": (
                    validation_history[-1][2] if validation_history else None
                ),
                "interpolation_prior": bool(model.selected_interpolation),
                "inner_validation_loss": {k: round(v, 4) for k, v in model.candidate_losses.items()},
            })
        if include_branch_gnn:
            branch_model = HeterogeneousGraphImputer(
                fit_rows, embedding_dim=24, seed=seed + fold_number
            ).fit(epochs=branch_epochs, mask_rate=mask_rate)
            models["branch_heterogeneous_gnn"] = branch_model
            branch_training.append({
                "epochs": branch_model.training_epochs,
                "first_masked_loss": branch_model.training_loss_history[0],
                "last_masked_loss": branch_model.training_loss_history[-1],
            })
        global_predictions = {f: _global_prediction(f, fit_rows) for f in SELF_REPORT_FIELDS}

        for pattern_number, pattern in enumerate(MASK_PATTERNS):
            hidden_cells = make_mask(rows, pattern, mask_rate,
                                     seed + fold_number * 1009 + pattern_number * 100003)
            local_hidden = {(local_of[i], f) for i, f in hidden_cells if i in local_of}
            model_predictions = {n: m.predict(test_rows, local_hidden) for n, m in models.items()}
            for index, feature in sorted(hidden_cells):
                fallback = global_predictions[feature]
                if index not in local_of or fallback is None:
                    continue
                row = rows[index]
                predictions = {
                    "training_median_mode": fallback,
                    REFERENCE_METHOD: _temporal_prediction(
                        rows, test_groups[(row["participant"], row["interval"])],
                        hidden_cells, index, feature, fallback),
                    **{n: p[local_of[index]][feature] for n, p in model_predictions.items()},
                }
                for method, predicted in predictions.items():
                    if _feature_type(feature) == "ordinal":
                        predicted = int(np.clip(np.rint(float(predicted)), 0, 7))
                    records[pattern][method][feature].append(
                        (row["participant"], row["values"][feature], predicted))
        if log:
            log(f"fold {fold_number + 1}/{folds} done in {time.time() - started:.0f}s")

    summary = {
        "evaluation": {
            "participants": dataset["participant_count"], "rows": dataset["row_count"],
            "folds": folds, "seed": seed, "mask_rate": mask_rate, "max_steps": max_steps,
            "hidden_dim": hidden, "branch_epochs": branch_epochs,
            "per_fold_training": dict(training), "branch_training": branch_training,
            "reference_method": REFERENCE_METHOD,
        },
        "patterns": {},
    }
    for pattern in MASK_PATTERNS:
        summary["patterns"][pattern] = {
            feature: _summarize_feature(records[pattern], methods, pattern, feature)
            for feature in SELF_REPORT_FIELDS
        }
    return summary


def _summarize_feature(records, methods, pattern, feature):
    kind = _feature_type(feature)
    metric = {"continuous": "mae", "ordinal": "ordinal_mae"}.get(kind, "macro_f1")
    higher_better = metric == "macro_f1"
    per_method = {}
    for method in methods:
        grouped = defaultdict(lambda: ([], []))
        for participant, actual, predicted in records[method][feature]:
            grouped[participant][0].append(actual)
            grouped[participant][1].append(predicted)
        per_method[method] = {p: _participant_metrics(feature, a, b) for p, (a, b) in grouped.items()}
    reference = per_method[REFERENCE_METHOD]
    summary = {"metric": metric, "targets": len(records[REFERENCE_METHOD][feature]), "methods": {}}
    for method in methods:
        scores = per_method[method]
        values = [m[metric] for m in scores.values() if m.get(metric) is not None]
        entry = {
            "mean": float(np.mean(values)) if values else None,
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
            "participants": len(values),
        }
        if method != REFERENCE_METHOD:
            differences = [
                (m[metric] - reference[p][metric]) * (1 if higher_better else -1)
                for p, m in scores.items() if p in reference and m.get(metric) is not None
            ]
            entry["improvement_vs_interpolation"] = paired_comparison(
                differences, seed=zlib.crc32(f"{pattern}|{feature}|{method}".encode()))
        summary["methods"][method] = entry
    return summary


def imputation_to_markdown(summary):
    evaluation = summary["evaluation"]
    methods = list(next(iter(summary["patterns"][MASK_PATTERNS[0]].values()))["methods"])
    compared = [m for m in methods if m != REFERENCE_METHOD]
    lines = [
        "# Time-aware graph imputation", "",
        "Aggregate-only participant-held-out evaluation of artificially masked observed values.", "",
        f"- Participants: {evaluation['participants']}; daily rows: {evaluation['rows']}; "
        f"folds: {evaluation['folds']}; seed: {evaluation['seed']}; mask rate: {evaluation['mask_rate']}",
        f"- Time-aware graph imputer: hidden {evaluation['hidden_dim']}, up to "
        f"{evaluation['max_steps']} Adam steps, early stopping on inner held-out training participants",
        f"- Original heterogeneous graph: {evaluation['branch_epochs']} masked-reconstruction epochs",
        "- Improvement = interpolation error minus method error (method F1 minus interpolation F1), "
        "per participant; positive favours the method. CI: participant bootstrap 95%.",
        "- Interpolation prior chosen per fold by inner-validation loss (`auto` variants):",
        *[f"  - `{name}`: " + ", ".join("prior" if f["interpolation_prior"] else "no prior" for f in info)
          for name, info in evaluation["per_fold_training"].items()],
        "", "## Features where the method differs from interpolation (95% CI excludes 0)", "",
    ]
    counts = []
    for pattern, features in summary["patterns"].items():
        for method in compared:
            tally = [0, 0, 0]
            for feature_summary in features.values():
                c = feature_summary["methods"][method]["improvement_vs_interpolation"]
                if c:
                    tally[0 if c["ci_low"] > 0 else 1 if c["ci_high"] < 0 else 2] += 1
            counts.append([pattern, f"`{method}`", *tally])
    lines += _table(["Mask", "Method", "Better", "Worse", "No clear difference"], counts)
    for pattern, features in summary["patterns"].items():
        table_rows = []
        for feature, feature_summary in features.items():
            cells = []
            for method in methods:
                entry = feature_summary["methods"][method]
                c = entry.get("improvement_vs_interpolation")
                cells.append("–" if entry["mean"] is None else f"{entry['mean']:.3g}" + (
                    f" (Δ {c['mean']:+.3g} [{c['ci_low']:+.2g}, {c['ci_high']:+.2g}])" if c else ""))
            table_rows.append([f"`{feature}`", feature_summary["metric"], feature_summary["targets"], *cells])
        lines += ["", f"## {pattern}", ""]
        lines += _table(["Feature", "Metric", "Targets", *[f"`{m}`" for m in methods]], table_rows)
    lines += ["", "Scores reconstruct artificially hidden observed values only; they do not "
              "establish recovery of naturally missing values or clinical utility."]
    return "\n".join(lines)


# -- Experiment 2: LH-surge-day detection from self-reports ---------------------
def surge_labels(rows):
    """1 = LH >= SURGE_RATIO x the participant/interval median LH; -1 = unscored."""
    labels = np.full(len(rows), -1, dtype=np.int64)
    for indices in _group_rows(rows).values():
        observed = [i for i in indices if rows[i]["values"]["lh"] is not None]
        if len(observed) >= SURGE_MIN_LH_DAYS:
            threshold = SURGE_RATIO * max(float(np.median([rows[i]["values"]["lh"] for i in observed])), 1e-6)
            for i in observed:
                labels[i] = int(rows[i]["values"]["lh"] >= threshold)
    return labels


class _FillStatistics:
    """Training median/mode fills and the self-report codec (levels, scales)."""

    def __init__(self, fit_rows):
        self.codec = FeatureCodec(fit_rows, SELF_REPORT_INPUT_FIELDS)
        self.fills = {}
        for feature in SELF_REPORT_INPUT_FIELDS:
            prediction = _global_prediction(feature, fit_rows)
            self.fills[feature] = prediction if prediction is not None else 0


def fill_inputs(rows, method, stats, imputer=None, reference=False):
    """Return filled self-report dicts for each row (original values kept)."""
    predictions = None
    if method == "interpolation":
        codec = stats.codec
        encoded, visible = codec.encode(rows)
        groups, days, _ = group_structure(rows)
        estimate, _, _ = interpolate(encoded, visible, codec.kinds, groups, days, codec.fallback_vector())
        predictions = [{
            feature: (float(estimate[i, j]) if kind != "categorical" else
                      codec.stats[feature]["levels"][int(estimate[i, j])] if codec.stats[feature]["levels"] else None)
            for j, (feature, kind) in enumerate(zip(codec.features, codec.kinds))
        } for i in range(len(rows))]
    elif method == "temporal_graph":
        predictions = imputer.predict_reference() if reference else imputer.predict(rows)
    elif method != "median_mode":
        raise ValueError("unknown fill method")
    filled = []
    for i, row in enumerate(rows):
        entry = {}
        for feature in SELF_REPORT_INPUT_FIELDS:
            value = row["values"][feature]
            if value is None and predictions is not None:
                value = predictions[i].get(feature)
            entry[feature] = stats.fills[feature] if value is None else value
        filled.append(entry)
    return filled


def design_sequences(rows, filled, stats):
    """Per participant/interval sequences of [values, missing flags, day gap]."""
    matrix = []
    for row, values in zip(rows, filled):
        vector = []
        for feature in SELF_REPORT_INPUT_FIELDS:
            if feature in NOMINAL_FEATURES:
                vector += [float(values[feature] == level) for level in stats.codec.stats[feature]["levels"]]
            else:
                vector.append(float(values[feature]) / stats.codec.scale(feature))
        vector += [float(row["values"][f] is None) for f in SELF_REPORT_INPUT_FIELDS]
        matrix.append(vector)
    matrix = np.asarray(matrix, dtype=np.float32)
    groups, days, _ = group_structure(rows)
    sequences = []
    for indices in groups:
        gaps = np.diff(days[indices], prepend=days[indices][0]).astype(np.float32)
        gap_feature = np.log1p(np.clip(gaps, 0, 30))[:, None] / math.log(31)
        sequences.append((indices, np.concatenate([matrix[indices], gap_feature], axis=1)))
    return sequences


class SurgeLSTM(nn.Module):
    def __init__(self, input_dim, hidden=32):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Linear(2 * hidden, 1)

    def forward(self, padded, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(padded, lengths, batch_first=True, enforce_sorted=False)
        output, _ = nn.utils.rnn.pad_packed_sequence(
            self.lstm(packed)[0], batch_first=True, total_length=padded.shape[1])
        return self.head(output)[..., 0]


def _pad(sequences, labels):
    lengths = [len(indices) for indices, _ in sequences]
    padded = np.zeros((len(sequences), max(lengths), sequences[0][1].shape[1]), dtype=np.float32)
    target = np.full((len(sequences), max(lengths)), -1, dtype=np.float32)
    for k, (indices, features) in enumerate(sequences):
        padded[k, :len(indices)] = features
        if labels is not None:
            target[k, :len(indices)] = labels[indices]
    return torch.tensor(padded), torch.tensor(lengths), torch.tensor(target)


def train_surge_model(train_sequences, train_labels, validation_sequences, validation_labels,
                      seed, epochs=150, patience=15):
    torch.manual_seed(seed)
    model = SurgeLSTM(train_sequences[0][1].shape[1])
    x, lengths, y = _pad(train_sequences, train_labels)
    scored = y >= 0
    pos_weight = torch.tensor(float((y == 0).sum()) / max(float((y == 1).sum()), 1.0))
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-3, weight_decay=1e-4)
    validation = _pad(validation_sequences, validation_labels) if validation_sequences else None
    best, best_state, stale = -math.inf, None, 0
    for _ in range(epochs):
        model.train()
        loss = nn.functional.binary_cross_entropy_with_logits(
            model(x, lengths)[scored], y[scored], pos_weight=pos_weight)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if validation is None:
            continue
        model.eval()
        with torch.no_grad():
            vx, vl, vy = validation
            auc = roc_auc(vy[vy >= 0].numpy() == 1, model(vx, vl)[vy >= 0].numpy())
        if auc is None:
            continue
        if auc > best + 1e-4:
            best, stale = auc, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


@torch.no_grad()
def score_sequences(models, sequences, row_count):
    scores = np.zeros(row_count)
    x, lengths, _ = _pad(sequences, None)
    total = sum(torch.sigmoid(model(x, lengths)).numpy() for model in models) / len(models)
    for k, (indices, _) in enumerate(sequences):
        scores[indices] = total[k, :len(indices)]
    return scores


def run_surge_cv(dataset, folds=5, seed=41, block_rate=0.2, max_steps=400, hidden=48,
                 lstm_seeds=3, log=None):
    rows = dataset["rows"]
    labels_all = surge_labels(rows)
    test_folds = _folds(sorted({row["participant"] for row in rows}), folds, seed)
    methods = ("median_mode", "interpolation", "temporal_graph")
    conditions = ("natural", "extra_block_masked")
    collected = {(m, c): [] for m in methods for c in conditions}
    selections = []

    def self_reports(selected):
        return [{**row, "values": {f: row["values"][f] for f in SELF_REPORT_INPUT_FIELDS}}
                for row in selected]

    for fold_number, test_participants in enumerate(test_folds):
        started = time.time()
        fit_index = [i for i, r in enumerate(rows) if r["participant"] not in test_participants]
        test_index = [i for i, r in enumerate(rows) if r["participant"] in test_participants]
        fit_rows = self_reports(rows[i] for i in fit_index)
        test_rows = self_reports(rows[i] for i in test_index)
        fit_labels, test_labels = labels_all[fit_index], labels_all[test_index]
        stats = _FillStatistics(fit_rows)

        rng = np.random.default_rng(seed + fold_number)
        fit_participants = sorted({r["participant"] for r in fit_rows})
        validation = set(rng.permutation(fit_participants)[:max(1, len(fit_participants) // 5)])
        in_validation = {i for i, r in enumerate(fit_rows) if r["participant"] in validation}

        imputer = TemporalGraphImputer(
            features=SELF_REPORT_INPUT_FIELDS, hidden=hidden, max_steps=max_steps, seed=seed + fold_number,
        ).fit(fit_rows)
        selections.append(bool(imputer.selected_interpolation))

        block = make_mask(test_rows, "contiguous_day_block", block_rate, seed + 31 * fold_number)
        blocked_rows = [
            {**row, "values": {f: None if (i, f) in block else v for f, v in row["values"].items()}}
            for i, row in enumerate(test_rows)
        ]
        for method in methods:
            sequences = design_sequences(
                fit_rows, fill_inputs(fit_rows, method, stats, imputer, reference=True), stats)
            train_seq = [s for s in sequences if s[0][0] not in in_validation]
            validation_seq = [s for s in sequences if s[0][0] in in_validation]
            models = [train_surge_model(train_seq, fit_labels, validation_seq, fit_labels,
                                        seed=seed + 101 * fold_number + k) for k in range(lstm_seeds)]
            for condition, query_rows in (("natural", test_rows), ("extra_block_masked", blocked_rows)):
                filled = fill_inputs(query_rows, method, stats, imputer)
                scores = score_sequences(models, design_sequences(query_rows, filled, stats), len(query_rows))
                for i, row in enumerate(test_rows):
                    if test_labels[i] >= 0:
                        collected[(method, condition)].append((
                            row["participant"], int(test_labels[i]), float(scores[i]),
                            all(row["values"][f] is None for f in SELF_REPORT_INPUT_FIELDS),
                            any((i, f) in block for f in SELF_REPORT_INPUT_FIELDS),
                        ))
        if log:
            log(f"surge fold {fold_number + 1}/{folds} done in {time.time() - started:.0f}s")

    summary = {
        "evaluation": {
            "participants": dataset["participant_count"], "rows": dataset["row_count"],
            "folds": folds, "seed": seed, "extra_block_rate": block_rate,
            "surge_definition": f"LH >= {SURGE_RATIO} x participant/interval median LH",
            "task": "retrospective (bidirectional) surge-day detection from self-reports only",
            "imputer_interpolation_prior_by_fold": selections,
        },
        "results": {},
    }
    for condition in conditions:
        for method in methods:
            records = collected[(method, condition)]
            labels = np.asarray([r[1] for r in records])
            scores = np.asarray([r[2] for r in records])
            missing = np.asarray([r[3] for r in records], dtype=bool)
            strata = {"all_scored_days": np.ones(len(records), dtype=bool),
                      "self_report_naturally_missing": missing, "self_report_present": ~missing}
            if condition == "extra_block_masked":
                strata["inside_extra_block"] = np.asarray([r[4] for r in records], dtype=bool)
            entry = {
                stratum: {
                    "days": int(chosen.sum()),
                    "positives": int(labels[chosen].sum()) if chosen.any() else 0,
                    "auroc": roc_auc(labels[chosen], scores[chosen]) if chosen.any() else None,
                    "auprc": average_precision(labels[chosen], scores[chosen]) if chosen.any() else None,
                }
                for stratum, chosen in strata.items()
            }
            if method != "median_mode":
                entry["auroc_difference_vs_median_mode"] = _bootstrap_auc_difference(
                    records, collected[("median_mode", condition)], seed)
            summary["results"][f"{condition}/{method}"] = entry
    return summary


def _bootstrap_auc_difference(left, right, seed, resamples=1000):
    by_participant = defaultdict(list)
    for position, record in enumerate(left):
        by_participant[record[0]].append(position)
    participants = list(by_participant)
    rng = np.random.default_rng(seed)
    labels = np.asarray([r[1] for r in left])
    left_scores, right_scores = np.asarray([r[2] for r in left]), np.asarray([r[2] for r in right])
    differences = []
    for _ in range(resamples):
        chosen = rng.choice(len(participants), size=len(participants), replace=True)
        positions = np.concatenate([by_participant[participants[c]] for c in chosen])
        a = roc_auc(labels[positions], left_scores[positions])
        b = roc_auc(labels[positions], right_scores[positions])
        if a is not None and b is not None:
            differences.append(a - b)
    if not differences:
        return None
    return {"mean": float(np.mean(differences)),
            "ci_low": float(np.percentile(differences, 2.5)),
            "ci_high": float(np.percentile(differences, 97.5))}


def surge_to_markdown(summary):
    evaluation = summary["evaluation"]
    fmt = lambda value: "–" if value is None else f"{value:.3f}"
    lines = [
        "# LH-surge-day detection from imputed self-reports", "",
        f"- Participants: {evaluation['participants']}; rows: {evaluation['rows']}; folds: {evaluation['folds']}",
        f"- Label: {evaluation['surge_definition']}; {evaluation['task']}.",
        "- Graph imputer interpolation prior selected per fold: " + ", ".join(
            "prior" if flag else "no prior" for flag in evaluation["imputer_interpolation_prior_by_fold"]),
        "- Bidirectional LSTM (3 seeds averaged) on filled self-reports + original missingness flags "
        "+ day gaps; hormones are never inputs. `extra_block_masked` additionally hides a contiguous "
        f"{evaluation['extra_block_rate']:.0%} self-report block in held-out participants.", "",
    ]
    lines += _table(["Condition / fill", "Stratum", "Days", "Positives", "AUROC", "AUPRC"], [
        [f"`{key}`", stratum, v["days"], v["positives"], fmt(v["auroc"]), fmt(v["auprc"])]
        for key, entry in summary["results"].items()
        for stratum, v in entry.items() if not stratum.startswith("auroc_difference")
    ])
    lines += ["", "AUROC difference versus median/mode fill (participant bootstrap 95% CI):", ""]
    lines += [f"- `{key}`: {d['mean']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]"
              for key, entry in summary["results"].items()
              for d in [entry.get("auroc_difference_vs_median_mode")] if d]
    lines += ["", "Device-measured LH defines the label; this is not a clinical ovulation test."]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path, help="local credentialed mcPHASES ZIP")
    source.add_argument("--synthetic", action="store_true", help="use synthetic data")
    parser.add_argument("--experiment", choices=("imputation", "surge", "both"), default="both")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--mask-rate", type=float, default=0.2)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--hidden", type=int, default=48)
    parser.add_argument("--branch-epochs", type=int, default=35,
                        help="training epochs for the original heterogeneous graph")
    parser.add_argument("--variants", nargs="+", choices=tuple(GRAPH_VARIANTS),
                        default=tuple(GRAPH_VARIANTS),
                        help="time-aware graph variants to evaluate")
    parser.add_argument("--synthetic-participants", type=int, default=30)
    parser.add_argument("--no-branch-gnn", action="store_true", help="skip the previous NumPy GNN")
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    dataset = (synthetic_rows(args.synthetic_participants, seed=args.seed)
               if args.synthetic else load_daily_data(args.archive))

    def log(message):
        print(message, file=sys.stderr, flush=True)

    common = dict(
        folds=args.folds, seed=args.seed, max_steps=args.max_steps, hidden=args.hidden, log=log,
    )
    outputs = {}
    if args.experiment in ("imputation", "both"):
        outputs["imputation"] = run_imputation_cv(
            dataset, mask_rate=args.mask_rate, include_branch_gnn=not args.no_branch_gnn,
            branch_epochs=args.branch_epochs, variants=args.variants, **common)
    if args.experiment in ("surge", "both"):
        outputs["surge"] = run_surge_cv(dataset, block_rate=args.mask_rate, **common)
    if args.format == "json":
        print(json.dumps(outputs, indent=2, sort_keys=True))
        return
    if args.synthetic:
        print("> **Synthetic data** — pipeline check only; not evidence about mcPHASES.\n")
    if "imputation" in outputs:
        print(imputation_to_markdown(outputs["imputation"]) + "\n")
    if "surge" in outputs:
        print(surge_to_markdown(outputs["surge"]))


if __name__ == "__main__":
    main()
