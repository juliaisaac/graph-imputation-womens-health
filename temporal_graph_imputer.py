#!/usr/bin/env python3
"""Time-aware graph imputer for daily mcPHASES records.

Day nodes attend to observed days of the same participant/interval within
``TEMPORAL_RADIUS`` days, link to cycle-day prototype nodes estimated from
visible flow, and exchange messages with typed feature nodes. Optionally each
day also receives the within-participant interpolation estimate, and output
heads predict a correction to it; ``use_interpolation="auto"`` trains with and
without that prior and keeps the lower inner-validation loss. Training masks
random cells, whole days or day blocks of some training participants while the
rest act as fully visible references, matching inference on held-out
participants. Hidden values are loss targets only, and population nodes
(feature and cycle prototypes) aggregate reference rows only. See README.md.
"""
import copy
import math
from collections import defaultdict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from mcphases_imputation import MASK_PATTERNS, SELF_REPORT_FIELDS, _feature_type, _mode, make_mask


TEMPORAL_RADIUS = 7
GAP_CAP = 30.0
CYCLE_BUCKETS = 40          # buckets 0..39 are known cycle days; 40 = unknown
UNKNOWN_BUCKET = CYCLE_BUCKETS
ONSET_QUIET_DAYS = 10       # bleeding after >= this many days without bleeding starts a cycle
BLEED_MIN_RANK = 2          # flow_volume rank >= "Light" counts as bleeding
Z_CLIP = 5.0


def _one_hot(codes, width, mask=None):
    out = np.zeros((len(codes), width))
    rows = np.arange(len(codes)) if mask is None else np.flatnonzero(mask)
    if width:
        out[rows, codes[rows].astype(int)] = 1.0
    return out


class FeatureCodec:
    """Training-only encoders: log1p z-scores, ordinal ranks, category codes."""

    def __init__(self, rows, features):
        self.features = tuple(features)
        self.kinds = tuple(_feature_type(feature) for feature in self.features)
        self.stats = {}
        for feature, kind in zip(self.features, self.kinds):
            values = [row["values"][feature] for row in rows if row["values"][feature] is not None]
            if kind == "continuous":
                transformed = np.log1p(np.asarray(values or [0.0], dtype=np.float64))
                scale = float(transformed.std())
                scale = scale if scale > 1e-8 else 1.0
                mean = float(transformed.mean())
                self.stats[feature] = {
                    "mean": mean, "scale": scale, "max_log": float(transformed.max()),
                    "fallback": float((np.median(transformed) - mean) / scale),
                }
            elif kind == "ordinal":
                self.stats[feature] = {
                    "max_rank": 7 if feature == "flow_volume" else 5,
                    "fallback": float(np.rint(np.median(values))) if values else 0.0,
                }
            else:
                levels = sorted(set(values))
                self.stats[feature] = {
                    "levels": levels,
                    "index": {level: index for index, level in enumerate(levels)},
                    "fallback": float(levels.index(_mode(values)) if levels else 0),
                }
        self.nominal_width = max(
            [len(self.stats[f]["levels"]) for f, k in zip(self.features, self.kinds)
             if k == "categorical"] or [0]
        )

    def scale(self, feature):
        return self.stats[feature].get("max_rank", 1.0)

    def encode(self, rows):
        """Return encoded values and a mask of usable observed values."""
        values = np.zeros((len(rows), len(self.features)), dtype=np.float64)
        observed = np.zeros(values.shape, dtype=bool)
        for i, row in enumerate(rows):
            for j, (feature, kind) in enumerate(zip(self.features, self.kinds)):
                value = row["values"][feature]
                stat = self.stats[feature]
                if value is None or (kind == "categorical" and value not in stat["index"]):
                    continue  # nulls and unseen categories are unobserved inputs
                if kind == "continuous":
                    encoded = (math.log1p(float(value)) - stat["mean"]) / stat["scale"]
                    values[i, j] = float(np.clip(encoded, -Z_CLIP, Z_CLIP))
                else:
                    values[i, j] = float(value if kind == "ordinal" else stat["index"][value])
                observed[i, j] = True
        return values, observed

    def fallback_vector(self):
        return np.asarray([self.stats[f]["fallback"] for f in self.features], dtype=np.float64)

    def decode(self, feature_index, encoded):
        feature, kind = self.features[feature_index], self.kinds[feature_index]
        stat = self.stats[feature]
        if kind == "continuous":
            log_value = float(np.clip(encoded * stat["scale"] + stat["mean"], 0.0, stat["max_log"]))
            return float(np.expm1(log_value))
        if kind == "ordinal":
            return int(np.clip(math.floor(encoded + 0.5), 0, stat["max_rank"]))
        return stat["levels"][int(encoded)] if stat["levels"] else None


def group_structure(rows):
    """Row indices per participant/interval (each sorted by day), days, group ids."""
    groups = defaultdict(list)
    for row_index, row in enumerate(rows):
        groups[(row["participant"], row["interval"])].append(row_index)
    days = np.asarray([row["day"] for row in rows], dtype=np.int64)
    ordered = [np.asarray(ix, dtype=np.int64) for ix in groups.values()]
    ordered = [ix[np.argsort(days[ix], kind="stable")] for ix in ordered]
    group_id = np.zeros(len(rows), dtype=np.int64)
    for number, indices in enumerate(ordered):
        group_id[indices] = number
    return ordered, days, group_id


def temporal_edges(groups, days, radius=TEMPORAL_RADIUS):
    """Directed edges between rows of one group within ``radius`` days."""
    sources, targets, gaps = [], [], []
    for indices in groups:
        group_days = days[indices]
        for position, target in enumerate(indices):
            low = np.searchsorted(group_days, group_days[position] - radius, "left")
            high = np.searchsorted(group_days, group_days[position] + radius, "right")
            for other in range(low, high):
                if other != position:
                    sources.append(indices[other])
                    targets.append(target)
                    gaps.append(group_days[other] - group_days[position])
    gaps = np.asarray(gaps, dtype=np.float64)
    attributes = np.stack([
        gaps / radius, np.abs(gaps) / radius, np.sign(gaps), np.exp(-np.abs(gaps) / 3.0),
    ], axis=1) if len(gaps) else np.zeros((0, 4))
    return np.asarray(sources, dtype=np.int64), np.asarray(targets, dtype=np.int64), attributes


def interpolate(values, visible, kinds, groups, days, fallback):
    """Within-group interpolation from visible values only.

    Returns the estimate in encoded space plus the day distances to the
    nearest visible value before/after (``GAP_CAP`` when none exists).
    Visible cells get their own value and zero gaps.
    """
    count, feature_count = values.shape
    estimate = np.tile(fallback, (count, 1))
    gap_before = np.full((count, feature_count), GAP_CAP)
    gap_after = np.full((count, feature_count), GAP_CAP)
    for indices in groups:
        group_days = days[indices]
        for j in range(feature_count):
            own = visible[indices, j]
            if not own.any():
                continue
            visible_days = group_days[own]
            visible_values = values[indices, j][own]
            last = len(visible_days) - 1
            before = np.searchsorted(visible_days, group_days, "left") - 1
            after = np.searchsorted(visible_days, group_days, "right")
            has_before, has_after = before >= 0, after <= last
            before, after = np.clip(before, 0, last), np.clip(after, 0, last)
            distance_before = np.where(has_before, group_days - visible_days[before], GAP_CAP).astype(float)
            distance_after = np.where(has_after, visible_days[after] - group_days, GAP_CAP).astype(float)
            value_before, value_after = visible_values[before], visible_values[after]
            if kinds[j] == "categorical":
                use_before = has_before & (~has_after | (distance_before <= distance_after))
                result = np.where(use_before, value_before, value_after)
            else:
                span = np.maximum(distance_before + distance_after, 1.0)
                linear = value_before + distance_before / span * (value_after - value_before)
                result = np.where(has_before & has_after, linear,
                                  np.where(has_before, value_before, value_after))
            estimate[indices, j] = np.where(own, values[indices, j], result)
            gap_before[indices, j] = np.minimum(np.where(own, 0.0, distance_before), GAP_CAP)
            gap_after[indices, j] = np.minimum(np.where(own, 0.0, distance_after), GAP_CAP)
    return estimate, gap_before, gap_after


def cycle_buckets(values, visible, groups, days, flow_index):
    """Days since the last / until the next menses onset, from visible flow only."""
    since = np.full(values.shape[0], UNKNOWN_BUCKET, dtype=np.int64)
    until = since.copy()
    if flow_index is None:
        return since, until
    for indices in groups:
        group_days = days[indices]
        bleeding = visible[indices, flow_index] & (values[indices, flow_index] >= BLEED_MIN_RANK)
        bleed_days = group_days[bleeding]
        if not len(bleed_days):
            continue
        onsets = np.asarray([bleed_days[0]] + [
            current for previous, current in zip(bleed_days[:-1], bleed_days[1:])
            if current - previous >= ONSET_QUIET_DAYS
        ])
        following = np.searchsorted(onsets, group_days, "right")
        last = following - 1
        days_since = np.where(last >= 0, group_days - onsets[np.clip(last, 0, None)], 10**6)
        days_until = np.where(following < len(onsets),
                              onsets[np.clip(following, None, len(onsets) - 1)] - group_days, 10**6)
        since[indices] = np.where(days_since < CYCLE_BUCKETS, days_since, UNKNOWN_BUCKET)
        until[indices] = np.where((days_until >= 1) & (days_until <= CYCLE_BUCKETS),
                                  days_until - 1, UNKNOWN_BUCKET)
    return since, until


def _segment_softmax(scores, index, size):
    maximum = torch.full((size,), -1e30, dtype=scores.dtype)
    maximum = maximum.scatter_reduce(0, index, scores, reduce="amax", include_self=True)
    weights = torch.exp(scores - maximum[index])
    totals = torch.zeros(size, dtype=scores.dtype).index_add(0, index, weights)
    return weights / (totals[index] + 1e-12)


class TemporalAttention(nn.Module):
    """Edge-conditioned attention; dense projections run per node, not per edge."""

    def __init__(self, hidden, edge_dim=4):
        super().__init__()
        self.source = nn.Linear(hidden, hidden)
        self.edge = nn.Linear(edge_dim, hidden)
        self.query = nn.Linear(hidden, hidden)
        self.key = nn.Linear(hidden, hidden)
        self.edge_score = nn.Linear(edge_dim, 1)
        self.output = nn.Linear(hidden, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.scale = 1.0 / math.sqrt(hidden)

    def forward(self, state, sources, targets, attributes):
        if sources.numel() == 0:
            return state
        messages = torch.relu(self.source(state).index_select(0, sources) + self.edge(attributes))
        keys = self.key(state).index_select(0, sources)
        scores = ((self.query(state).index_select(0, targets) * keys).sum(dim=1) * self.scale
                  + self.edge_score(attributes)[:, 0])
        weights = _segment_softmax(scores, targets, state.shape[0])
        aggregate = torch.zeros_like(state).index_add(0, targets, weights[:, None] * messages)
        return self.norm(state + self.output(aggregate))


class TemporalGraphNet(nn.Module):
    def __init__(self, codec, hidden=48, use_temporal=True, use_cycle=True,
                 use_feature_nodes=True, use_interpolation=True):
        super().__init__()
        self.codec, self.kinds = codec, codec.kinds
        self.use_temporal, self.use_cycle = use_temporal, use_cycle
        self.use_feature_nodes, self.use_interpolation = use_feature_nodes, use_interpolation
        input_dim = 5 if use_cycle else 0
        for feature, kind in zip(codec.features, self.kinds):
            if kind == "categorical":
                width = len(codec.stats[feature]["levels"])
                input_dim += 2 * width + 5 if use_interpolation else width + 1
            else:
                input_dim += 7 if use_interpolation else 2
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden)
        )
        self.input_norm = nn.LayerNorm(hidden)
        if use_feature_nodes:
            value_dim = 1 + codec.nominal_width
            self.feature_embeddings = nn.Parameter(torch.randn(len(codec.features), hidden) * 0.1)
            self.value_to_feature = nn.Linear(value_dim, hidden)
            self.day_to_feature = nn.Linear(hidden, hidden)
            self.feature_message = nn.Linear(hidden, hidden)
            self.value_message = nn.Linear(value_dim, hidden)
            self.feature_to_day = nn.Linear(hidden, hidden)
            self.feature_norm = nn.LayerNorm(hidden)
        if use_temporal:
            self.temporal_first = TemporalAttention(hidden)
            self.temporal_second = TemporalAttention(hidden)
        if use_cycle:
            self.cycle_projection = nn.Linear(2 * hidden, hidden)
            self.cycle_norm = nn.LayerNorm(hidden)
        self.participant_projection = nn.Linear(hidden, hidden)
        self.participant_norm = nn.LayerNorm(hidden)

        self.head_slices = []
        self.ordinal_alpha = nn.ParameterDict()
        self.ordinal_thresholds = nn.ParameterDict()
        self.ordinal_temperature = nn.ParameterDict()
        self.nominal_gain = nn.ParameterDict()
        for feature_index, (feature, kind) in enumerate(zip(codec.features, self.kinds)):
            key = str(feature_index)
            width = 1
            if kind == "ordinal":
                # thresholds start at k + 0.5: first value plus cumulative softplus(.) = 1 steps
                increments = torch.full((codec.stats[feature]["max_rank"] - 1,), math.log(math.e - 1.0))
                self.ordinal_alpha[key] = nn.Parameter(torch.tensor(1.0))
                self.ordinal_thresholds[key] = nn.Parameter(torch.cat([torch.tensor([0.5]), increments]))
                self.ordinal_temperature[key] = nn.Parameter(torch.tensor(math.log(4.0)))
            elif kind == "categorical":
                width = max(1, len(codec.stats[feature]["levels"]))
                self.nominal_gain[key] = nn.Parameter(torch.tensor(3.0))
            start = self.head_slices[-1][1] if self.head_slices else 0
            self.head_slices.append((start, start + width))
        # one batched head: shared hidden layer, zero-initialised correction outputs
        self.head_hidden = nn.Sequential(nn.Linear(hidden, 2 * hidden), nn.ReLU())
        self.head_output = nn.Linear(2 * hidden, self.head_slices[-1][1])
        nn.init.zeros_(self.head_output.weight)
        nn.init.zeros_(self.head_output.bias)

    def build_inputs(self, graph, visible):
        codec, values = self.codec, graph["values"]
        count, feature_count = values.shape
        interp = self.use_interpolation
        fallback = codec.fallback_vector()
        estimate, gap_before, gap_after = interpolate(
            values, visible, self.kinds, graph["groups"], graph["days"], fallback
        )
        if not interp:
            estimate = np.tile(fallback, (count, 1))
        columns = []
        edge_values = np.zeros((count, feature_count, 1 + codec.nominal_width))
        for j, (feature, kind) in enumerate(zip(codec.features, self.kinds)):
            vis = visible[:, j]
            if kind == "categorical":
                width = len(codec.stats[feature]["levels"])
                columns += [_one_hot(values[:, j], width, vis), vis[:, None].astype(float)]
                if interp:
                    columns.append(_one_hot(estimate[:, j], width))
                rows = np.flatnonzero(vis)
                edge_values[rows, j, 1 + values[rows, j].astype(int)] = 1.0
            else:
                scaled = np.where(vis, values[:, j] / codec.scale(feature), 0.0)
                columns += [scaled[:, None], vis[:, None].astype(float)]
                if interp:
                    columns.append((estimate[:, j] / codec.scale(feature))[:, None])
                edge_values[:, j, 0] = scaled
            if interp:
                columns.append(np.stack([
                    gap_before[:, j] / GAP_CAP, gap_after[:, j] / GAP_CAP,
                    gap_before[:, j] < GAP_CAP, gap_after[:, j] < GAP_CAP,
                ], axis=1).astype(float))
        flow_index = codec.features.index("flow_volume") if "flow_volume" in codec.features else None
        since, until = cycle_buckets(values, visible, graph["groups"], graph["days"], flow_index)
        if self.use_cycle:
            since_known, until_known = since < UNKNOWN_BUCKET, until < UNKNOWN_BUCKET
            angle = 2 * math.pi * np.where(since_known, since, 0) / 28.0
            columns.append(np.stack([
                since_known, np.where(since_known, np.sin(angle), 0.0),
                np.where(since_known, np.cos(angle), 0.0),
                until_known, np.where(until_known, until / CYCLE_BUCKETS, 0.0),
            ], axis=1).astype(float))
        cycle_one_hot = np.zeros((count, 2, CYCLE_BUCKETS + 1), dtype=np.float32)
        cycle_one_hot[np.arange(count), 0, since] = 1.0
        cycle_one_hot[np.arange(count), 1, until] = 1.0
        cycle_one_hot[:, :, UNKNOWN_BUCKET] = 0.0
        return {
            "x": torch.tensor(np.concatenate(columns, axis=1), dtype=torch.float32),
            "estimate": torch.tensor(estimate, dtype=torch.float32),
            "visible": torch.tensor(visible, dtype=torch.float32),
            "edge_values": torch.tensor(edge_values, dtype=torch.float32),
            "cycle_one_hot": torch.tensor(cycle_one_hot),
        }

    def forward(self, graph, inputs):
        state = self.input_norm(self.encoder(inputs["x"]))
        reference = graph["reference_t"].float()[:, None]
        count, hidden = state.shape
        edges = (graph["edge_sources"], graph["edge_targets"], graph["edge_attributes"])

        if self.use_feature_nodes:
            mask, edge_values = inputs["visible"], inputs["edge_values"]  # N x F, N x F x V
            reference_mask = mask * reference
            to_feature = self.day_to_feature(state)[:, None, :] + self.value_to_feature(edge_values)
            totals = torch.einsum("nf,nfh->fh", reference_mask, to_feature)
            counts = reference_mask.sum(dim=0).clamp(min=1.0)
            feature_state = self.feature_embeddings + totals / counts[:, None]
            to_day = torch.relu(
                self.feature_message(feature_state)[None, :, :] + self.value_message(edge_values)
            )
            day_totals = torch.einsum("nf,nfh->nh", mask, to_day)
            day_counts = mask.sum(dim=1).clamp(min=1.0).sqrt()
            state = self.feature_norm(state + self.feature_to_day(day_totals / day_counts[:, None]))

        if self.use_temporal:
            state = self.temporal_first(state, *edges)

        if self.use_cycle:
            prototypes = []
            for family in range(2):
                one_hot = inputs["cycle_one_hot"][:, family, :]          # N x B
                weighted = one_hot * reference
                counts = weighted.sum(dim=0).clamp(min=1.0)
                prototypes.append(one_hot @ ((weighted.t() @ state) / counts[:, None]))
            state = self.cycle_norm(state + self.cycle_projection(torch.cat(prototypes, dim=1)))

        group_id = graph["group_t"]
        group_count = int(group_id.max()) + 1 if count else 0
        group_totals = torch.zeros(group_count, hidden).index_add(0, group_id, state)
        group_counts = torch.zeros(group_count).index_add(0, group_id, torch.ones(count))
        group_mean = group_totals / group_counts.clamp(min=1.0)[:, None]
        state = self.participant_norm(state + self.participant_projection(group_mean[group_id]))

        if self.use_temporal:
            state = self.temporal_second(state, *edges)
        return state

    def head_outputs(self, state, estimate):
        """Per-feature outputs; corrections are added to the base estimate."""
        outputs = []
        corrections = self.head_output(self.head_hidden(state))
        for feature_index, kind in enumerate(self.kinds):
            start, end = self.head_slices[feature_index]
            correction, base, key = corrections[:, start:end], estimate[:, feature_index], str(feature_index)
            if kind == "continuous":
                outputs.append(base + correction[:, 0])
            elif kind == "ordinal":
                raw = self.ordinal_thresholds[key]
                thresholds = torch.cat([raw[:1], raw[:1] + torch.cumsum(F.softplus(raw[1:]), 0)])
                score = self.ordinal_alpha[key] * base + correction[:, 0]
                temperature = torch.exp(self.ordinal_temperature[key])
                outputs.append((score[:, None] - thresholds[None, :]) * temperature)
            else:
                width = correction.shape[1]
                prior = F.one_hot(base.long().clamp(0, width - 1), width).float()
                outputs.append(self.nominal_gain[key] * prior + correction)
        return outputs

    def predict_outputs(self, graph, visible):
        inputs = self.build_inputs(graph, visible)
        return self.head_outputs(self(graph, inputs), inputs["estimate"])


class TemporalGraphImputer:
    """Inductive imputer; held-out rows only connect to reference (fit) rows."""

    def __init__(
        self, features=SELF_REPORT_FIELDS, hidden=48, use_temporal=True,
        use_cycle=True, use_feature_nodes=True, use_interpolation="auto",
        max_steps=400, learning_rate=3e-3, query_fraction=0.3,
        mask_rate_range=(0.1, 0.4), validation_fraction=0.2, eval_every=10,
        patience=8, seed=0,
    ):
        self.features = tuple(features)
        self.hidden = hidden
        self.options = {
            "use_temporal": use_temporal, "use_cycle": use_cycle,
            "use_feature_nodes": use_feature_nodes, "use_interpolation": use_interpolation,
        }
        self.max_steps = max_steps
        self.learning_rate = learning_rate
        self.query_fraction = query_fraction
        self.mask_rate_range = mask_rate_range
        self.validation_fraction = validation_fraction
        self.eval_every = eval_every
        self.patience = patience
        self.seed = seed
        self.history = []

    def _graph(self, rows, reference_mask):
        values, observed = self.codec.encode(rows)
        groups, days, group_id = group_structure(rows)
        sources, targets, attributes = temporal_edges(groups, days)
        return {
            "rows": rows, "values": values, "observed": observed, "groups": groups, "days": days,
            "group_t": torch.tensor(group_id),
            "reference_t": torch.tensor(np.asarray(reference_mask, dtype=bool)),
            "edge_sources": torch.tensor(sources),
            "edge_targets": torch.tensor(targets),
            "edge_attributes": torch.tensor(attributes, dtype=torch.float32),
        }

    def _loss(self, outputs, graph, hidden_mask):
        losses = []
        for j, kind in enumerate(self.codec.kinds):
            target_rows = np.flatnonzero(hidden_mask[:, j])
            if not len(target_rows):
                continue
            target = torch.tensor(graph["values"][target_rows, j], dtype=torch.float32)
            output = outputs[j][torch.tensor(target_rows)]
            if kind == "continuous":
                losses.append(F.huber_loss(output, target, delta=1.0))
            elif kind == "ordinal":
                levels = torch.arange(output.shape[1], dtype=torch.float32)
                exceed = (target[:, None] > levels[None, :]).float()
                losses.append(F.binary_cross_entropy_with_logits(output, exceed))
            else:
                losses.append(F.cross_entropy(output, target.long()))
        return torch.stack(losses).mean() if losses else None

    def _mask_participants(self, graph, participants, pattern, rate, seed):
        """Hide observed cells of ``participants`` with one of the evaluation masks."""
        rows = graph["rows"]
        indices = [i for i, row in enumerate(rows) if row["participant"] in participants]
        hidden = np.zeros_like(graph["observed"])
        for local, feature in make_mask([rows[i] for i in indices], pattern, rate, seed):
            if feature in self.features:
                hidden[indices[local], self.features.index(feature)] = True
        return hidden & graph["observed"]

    def fit(self, fit_rows):
        """Fit on ``fit_rows``.

        With ``use_interpolation="auto"`` two candidates are trained on the
        same inner split and mask sequence, with and without the interpolation
        prior, and the one with the lower inner-validation loss is kept. Only
        training participants are involved, never outer test participants.
        """
        if not fit_rows:
            raise ValueError("fit_rows must not be empty")
        self.codec = FeatureCodec(fit_rows, self.features)
        self.reference_rows = list(fit_rows)
        requested = self.options["use_interpolation"]
        candidates = [True, False] if requested == "auto" else [bool(requested)]
        if self.max_steps <= 0:
            candidates = candidates[:1]  # untrained: the interpolation prior if allowed
        split = self._inner_split(fit_rows)
        results = []
        for use_interpolation in candidates:
            options = dict(self.options, use_interpolation=use_interpolation)
            results.append((*self._train_candidate(options, split), use_interpolation))
        self.candidate_losses = {
            ("interpolation_prior" if flag else "no_interpolation_prior"): loss
            for _, loss, _, flag in results
        }
        # ties (e.g. no validation participants -> inf) keep the first candidate
        best = min(range(len(results)), key=lambda i: (results[i][1], i))
        self.model, _, self.history, self.selected_interpolation = results[best]
        return self

    def _inner_split(self, fit_rows):
        rng = np.random.default_rng(self.seed)
        participants = sorted({row["participant"] for row in fit_rows})
        shuffled = list(rng.permutation(participants))
        validation_count = (
            max(1, int(round(len(participants) * self.validation_fraction)))
            if len(participants) >= 5 else 0
        )
        validation = set(shuffled[:validation_count])
        train_participants = [p for p in participants if p not in validation]
        train_rows = [row for row in fit_rows if row["participant"] not in validation]
        if not validation:
            return train_participants, train_rows, None, None
        self.codec = FeatureCodec(train_rows, self.features)
        ordered = train_rows + [row for row in fit_rows if row["participant"] in validation]
        graph = self._graph(ordered, np.arange(len(ordered)) < len(train_rows))
        masks = [
            self._mask_participants(graph, validation, pattern, 0.2, self.seed + 7919 * number)
            for number, pattern in enumerate(MASK_PATTERNS)
        ]
        return train_participants, train_rows, graph, masks

    def _train_candidate(self, options, split):
        train_participants, train_rows, validation_graph, validation_masks = split
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed + 1)
        model = TemporalGraphNet(self.codec, hidden=self.hidden, **options)
        train_graph = self._graph(train_rows, np.ones(len(train_rows), dtype=bool))
        optimizer = torch.optim.Adam(model.parameters(), lr=self.learning_rate)
        history, best_loss, best_state, stale = [], math.inf, None, 0
        query_count = max(1, int(round(len(train_participants) * self.query_fraction)))
        for step in range(1, self.max_steps + 1):
            model.train()
            query = set(rng.choice(train_participants, size=query_count, replace=False))
            pattern = MASK_PATTERNS[int(rng.integers(len(MASK_PATTERNS)))]
            rate = float(rng.uniform(*self.mask_rate_range))
            hidden_mask = self._mask_participants(
                train_graph, query, pattern, rate, int(rng.integers(2**31))
            )
            if not hidden_mask.any():
                continue
            reference = [row["participant"] not in query for row in train_rows]
            train_graph["reference_t"] = torch.tensor(reference)
            outputs = model.predict_outputs(train_graph, train_graph["observed"] & ~hidden_mask)
            loss = self._loss(outputs, train_graph, hidden_mask)
            if loss is None:
                continue
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            if validation_graph is not None and step % self.eval_every == 0:
                validation_loss = self._validation_loss(model, validation_graph, validation_masks)
                history.append((step, loss.item(), validation_loss))
                if validation_loss < best_loss - 1e-4:
                    best_loss, stale = validation_loss, 0
                    best_state = copy.deepcopy(model.state_dict())
                else:
                    stale += 1
                    if stale >= self.patience:
                        break
        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        return model, best_loss, history

    @torch.no_grad()
    def _validation_loss(self, model, graph, masks):
        model.eval()
        total = []
        for hidden_mask in masks:
            if hidden_mask.any():
                outputs = model.predict_outputs(graph, graph["observed"] & ~hidden_mask)
                loss = self._loss(outputs, graph, hidden_mask)
                if loss is not None:
                    total.append(float(loss))
        return float(np.mean(total)) if total else math.inf

    @torch.no_grad()
    def _decode(self, outputs, row_indices):
        codec = self.codec
        predictions = [dict() for _ in row_indices]
        index = torch.tensor(np.asarray(row_indices, dtype=np.int64))
        for j, (feature, kind) in enumerate(zip(codec.features, codec.kinds)):
            output = outputs[j][index]
            if kind == "continuous":
                encoded = output.numpy()
            elif kind == "ordinal":
                encoded = (torch.sigmoid(output) > 0.5).sum(dim=1).numpy()
            else:
                encoded = output.argmax(dim=1).numpy()
            for position, value in enumerate(encoded):
                predictions[position][feature] = codec.decode(j, float(value))
        return predictions

    @torch.no_grad()
    def predict(self, rows, hidden=()):
        """Predict every feature for ``rows``; ``hidden`` holds (row, feature) pairs to blank."""
        combined = self.reference_rows + list(rows)
        offset = len(self.reference_rows)
        graph = self._graph(combined, np.arange(len(combined)) < offset)
        visible = graph["observed"].copy()
        for row_index, feature in hidden:
            if feature in self.features:
                visible[offset + row_index, self.features.index(feature)] = False
        return self._decode(self.model.predict_outputs(graph, visible), range(offset, len(combined)))

    @torch.no_grad()
    def predict_reference(self):
        """Predict the fit rows themselves from a reference-only graph (no duplicates)."""
        graph = self._graph(self.reference_rows, np.ones(len(self.reference_rows), dtype=bool))
        outputs = self.model.predict_outputs(graph, graph["observed"])
        return self._decode(outputs, range(len(self.reference_rows)))
