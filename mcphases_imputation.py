#!/usr/bin/env python3
"""Local-only cross-validated graph imputation for mcPHASES daily self-reports."""
import argparse
import csv
import io
import json
import math
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from mcphases_inventory import NULL_TOKENS, _study_day


CONTINUOUS_FEATURES = ("lh", "estrogen", "pdg")
NOMINAL_FEATURES = ("flow_color",)
FLOW_VOLUME_ORDER = (
    "Not at all",
    "Spotting / Very Light",
    "Light",
    "Somewhat Light",
    "Moderate",
    "Somewhat Heavy",
    "Heavy",
    "Very Heavy",
)
ORDINAL_FEATURES = (
    "flow_volume",
    "appetite",
    "exerciselevel",
    "headaches",
    "cramps",
    "sorebreasts",
    "fatigue",
    "sleepissue",
    "moodswing",
    "stress",
    "foodcravings",
    "indigestion",
    "bloating",
)
SELF_REPORT_FIELDS = (
    *CONTINUOUS_FEATURES,
    *ORDINAL_FEATURES,
    "flow_color",
)
SELF_REPORT_INPUT_FIELDS = (*ORDINAL_FEATURES, "flow_color")
HORMONE_TARGETS = ("lh", "estrogen")
EXPECTED_COLUMNS = {
    "id",
    "study_interval",
    "day_in_study",
    *SELF_REPORT_FIELDS,
}
BASELINES = (
    "training_median_mode",
    "within_participant_temporal",
    "temporal_neighbor_baseline",
    "participant_profile_neighbor",
    "heterogeneous_gnn",
    "gnn_without_participant_edges",
    "gnn_without_temporal_edges",
    "gnn_feature_only",
)
MASK_PATTERNS = ("random_cell", "random_day", "contiguous_day_block")
NEIGHBOR_COUNT = 5
MAX_TARGET_DAY_DISTANCE = 14
DAY_DISTANCE_SCALE = 7.0


def _is_missing(value):
    return value is None or value.strip().casefold() in NULL_TOKENS


def _feature_type(feature):
    if feature in CONTINUOUS_FEATURES:
        return "continuous"
    if feature in NOMINAL_FEATURES:
        return "categorical"
    if feature in ORDINAL_FEATURES:
        return "ordinal"
    raise ValueError("unsupported mcPHASES feature")


def _ordinal_value(feature, value):
    """Convert documented ordered response levels to stable integer ranks."""
    token = value.strip()
    if feature == "flow_volume":
        order = FLOW_VOLUME_ORDER
        try:
            return order.index(token)
        except ValueError as exc:
            raise ValueError("unknown flow_volume level") from exc

    level = token.casefold()
    levels = {
        "not at all": 0,
        "very low/little": 1,
        "very low": 1,
        "low": 2,
        "moderate": 3,
        "high": 4,
        "very high": 5,
    }
    if level in levels:
        return levels[level]
    try:
        numeric = float(token)
    except ValueError as exc:
        raise ValueError("unknown ordinal response level") from exc
    if (
        not math.isfinite(numeric)
        or not numeric.is_integer()
        or numeric < 0
        or numeric > 5
    ):
        raise ValueError("ordinal numeric response must be an integer in 0-5")
    return int(numeric)


def _parse_value(feature, raw):
    if _is_missing(raw):
        return None
    if feature in CONTINUOUS_FEATURES:
        try:
            value = float(raw)
        except ValueError as exc:
            raise ValueError("non-numeric hormone value") from exc
        if not math.isfinite(value) or value < 0:
            raise ValueError("hormone value must be finite and nonnegative")
        return value
    if feature in ORDINAL_FEATURES:
        return _ordinal_value(feature, raw)
    return raw.strip()


def load_daily_data(archive_path):
    """Read only the daily self-report/hormone member into local memory."""
    rows = []
    seen_keys = set()
    participants = set()
    with ZipFile(archive_path) as archive:
        members = [
            member for member in archive.namelist()
            if Path(member).name == "hormones_and_selfreport.csv"
        ]
        if len(members) != 1:
            raise ValueError("ZIP must contain exactly one hormones_and_selfreport.csv")
        with archive.open(members[0]) as binary:
            text = io.TextIOWrapper(binary, encoding="utf-8-sig", newline="")
            reader = csv.DictReader(text)
            columns = set(reader.fieldnames or ())
            missing_columns = EXPECTED_COLUMNS - columns
            if missing_columns:
                raise ValueError("daily self-report table is missing required columns")

            for record in reader:
                participant = record["id"].strip()
                interval = record["study_interval"].strip()
                day = _study_day(record["day_in_study"])
                if not participant or not interval or day is None:
                    raise ValueError("daily self-report table has a row without a valid day key")
                key = (participant, interval, day)
                if key in seen_keys:
                    raise ValueError("daily self-report table has repeated participant-day keys")
                seen_keys.add(key)
                participants.add(participant)
                values = {
                    feature: _parse_value(feature, record.get(feature, ""))
                    for feature in SELF_REPORT_FIELDS
                }
                rows.append({
                    "participant": participant,
                    "interval": interval,
                    "day": day,
                    "values": values,
                })

    if not rows:
        raise ValueError("daily self-report table contains no valid participant-day rows")
    rows.sort(key=lambda row: (row["participant"], row["interval"], row["day"]))
    return {
        "rows": rows,
        "participant_count": len(participants),
        "row_count": len(rows),
    }


def _present(value):
    return value is not None


def _group_rows(rows):
    grouped = defaultdict(list)
    for row_index, row in enumerate(rows):
        grouped[(row["participant"], row["interval"])].append(row_index)
    return grouped


def make_mask(rows, pattern, rate, seed):
    """Select observed cells to hide; null fields are never evaluation targets."""
    if pattern not in MASK_PATTERNS:
        raise ValueError("unsupported masking pattern")
    if not 0 < rate < 1:
        raise ValueError("mask rate must be strictly between zero and one")
    rng = np.random.default_rng(seed)
    hidden = set()

    if pattern == "random_cell":
        for row_index, row in enumerate(rows):
            for feature, value in row["values"].items():
                if _present(value) and rng.random() < rate:
                    hidden.add((row_index, feature))
        return hidden

    for group_indices in _group_rows(rows).values():
        if pattern == "random_day":
            selected = [
                row_index for row_index in group_indices
                if rng.random() < rate
            ]
        else:
            days = [rows[row_index]["day"] for row_index in group_indices]
            start_day, end_day = min(days), max(days)
            span = end_day - start_day + 1
            block_length = max(1, min(span, round(span * rate)))
            block_start = int(rng.integers(start_day, end_day - block_length + 2))
            block_end = block_start + block_length
            selected = [
                row_index for row_index in group_indices
                if block_start <= rows[row_index]["day"] < block_end
            ]
        for row_index in selected:
            for feature, value in rows[row_index]["values"].items():
                if _present(value):
                    hidden.add((row_index, feature))
    return hidden


def _folds(participants, fold_count, seed):
    if fold_count < 2 or fold_count > len(participants):
        raise ValueError("fold count must be between 2 and participant count")
    ordered = np.asarray(sorted(participants), dtype=object)
    np.random.default_rng(seed).shuffle(ordered)
    return [set(part) for part in np.array_split(ordered, fold_count)]


def _fit_feature_statistics(
    rows, fit_indices, visible_mask=None, features=SELF_REPORT_FIELDS
):
    stats = {}
    for feature in features:
        kind = _feature_type(feature)
        feature_index = features.index(feature)
        values = [
            rows[index]["values"][feature]
            for index in fit_indices
            if visible_mask is None or visible_mask[index, feature_index]
            if _present(rows[index]["values"][feature])
        ]
        if kind == "continuous":
            transformed = np.log1p(np.asarray(values, dtype=np.float64))
            spread = float(np.std(transformed)) if len(transformed) else 0.0
            stats[feature] = {
                "mean": float(np.mean(transformed)) if len(transformed) else 0.0,
                "scale": spread if spread > 1e-8 else 1.0,
                "median": float(np.median(values)) if values else 0.0,
                "max": float(np.max(values)) if values else 0.0,
            }
        elif kind == "ordinal":
            stats[feature] = {
                "median": float(np.median(values)) if values else 0.0,
                "scale": 5.0 if feature != "flow_volume" else float(len(FLOW_VOLUME_ORDER) - 1),
            }
        else:
            stats[feature] = {"mode": _mode(values)}
    return stats


def _mode(values, weights=None):
    counts = Counter()
    if weights is None:
        counts.update(values)
    else:
        for value, weight in zip(values, weights):
            counts[value] += float(weight)
    if not counts:
        return None
    best = max(counts.values())
    return min((value for value, count in counts.items() if count == best), key=str)


def _global_prediction(feature, fit_rows):
    values = [
        row["values"][feature]
        for row in fit_rows
        if _present(row["values"][feature])
    ]
    kind = _feature_type(feature)
    if not values:
        return None
    if kind == "continuous":
        return float(np.median(values))
    if kind == "ordinal":
        max_rank = 7 if feature == "flow_volume" else 5
        return int(np.clip(np.rint(np.median(values)), 0, max_rank))
    return _mode(values)


def _profile_value(feature, values):
    if not values:
        return None
    if _feature_type(feature) == "categorical":
        return _mode(values)
    return float(np.median(values))


def _build_profiles(rows, row_indices, hidden, exclude_hidden):
    group_rows = defaultdict(list)
    for row_index in row_indices:
        row = rows[row_index]
        group_rows[(row["participant"], row["interval"])].append(row_index)
    profiles = {}
    for group, group_indices in group_rows.items():
        profile = {}
        for feature in SELF_REPORT_FIELDS:
            values = []
            for row_index in group_indices:
                if exclude_hidden and (row_index, feature) in hidden:
                    continue
                value = rows[row_index]["values"][feature]
                if _present(value):
                    values.append(value)
            profile[feature] = _profile_value(feature, values)
        profiles[group] = profile
    return profiles


def _profile_distance(feature, left, right, stats):
    if left is None or right is None:
        return None
    kind = _feature_type(feature)
    if kind == "categorical":
        return 0.0 if left == right else 1.0
    if kind == "ordinal":
        return min(1.0, abs(float(left) - float(right)) / stats[feature]["scale"])
    left_log = math.log1p(float(left))
    right_log = math.log1p(float(right))
    return min(1.0, abs(left_log - right_log) / (3.0 * stats[feature]["scale"]))


def _profile_similarity(
    query, reference, target_feature, stats, features=SELF_REPORT_FIELDS
):
    distances = [
        distance
        for feature in features
        if target_feature is None or feature != target_feature
        for distance in [_profile_distance(
            feature, query.get(feature), reference.get(feature), stats
        )]
        if distance is not None
    ]
    if not distances:
        return 0.0
    return math.exp(-float(np.mean(distances)))


def _visible_participant_profiles(rows, visible_mask, features=SELF_REPORT_FIELDS):
    profile_values = defaultdict(lambda: defaultdict(list))
    for row_index, row in enumerate(rows):
        for feature_index, feature in enumerate(features):
            if visible_mask[row_index, feature_index]:
                profile_values[row["participant"]][feature].append(
                    row["values"][feature]
                )
    return {
        participant: {
            feature: _profile_value(feature, values)
            for feature, values in fields.items()
        }
        for participant, fields in profile_values.items()
    }


def _participant_neighbors(
    rows, visible_mask, stats, fit_participants=None, features=SELF_REPORT_FIELDS
):
    """Build visible-profile peers; held-out participants can only query fit peers."""
    profiles = _visible_participant_profiles(rows, visible_mask, features)
    participants = list(profiles)
    fit_participants = (
        set(participants) if fit_participants is None else set(fit_participants)
    )
    neighbors = {participant: [] for participant in participants}
    for participant in participants:
        candidates = [
            other for other in participants
            if other != participant and other in fit_participants
        ]
        similarities = [
            (
                _profile_similarity(
                    profiles[participant], profiles[other], None, stats, features
                ),
                other,
            )
            for other in candidates
        ]
        similarities = [(score, other) for score, other in similarities if score > 0]
        if not similarities:
            continue
        cutoff_index = min(NEIGHBOR_COUNT, len(similarities)) - 1
        cutoff = sorted((score for score, _ in similarities), reverse=True)[cutoff_index]
        neighbors[participant] = [
            (other, score)
            for score, other in similarities
            if score >= cutoff - 1e-12
        ]
    return neighbors


def _temporal_neighbors(rows):
    """Return only observed rows on immediately adjacent calendar days."""
    groups = defaultdict(dict)
    for row_index, row in enumerate(rows):
        groups[(row["participant"], row["interval"])][row["day"]] = row_index
    neighbors = [[] for _ in rows]
    for days in groups.values():
        for day, row_index in days.items():
            if day - 1 in days:
                neighbors[row_index].append(days[day - 1])
            if day + 1 in days:
                neighbors[row_index].append(days[day + 1])
    return neighbors


def _group_observed_values(rows, row_indices, hidden, feature):
    values = defaultdict(list)
    for row_index in row_indices:
        if (row_index, feature) in hidden:
            continue
        value = rows[row_index]["values"][feature]
        if _present(value):
            values[rows[row_index]["day"]].append(value)
    return values


def _temporal_prediction(rows, group_indices, hidden, row_index, feature, fallback):
    day = rows[row_index]["day"]
    values_by_day = _group_observed_values(rows, group_indices, hidden, feature)
    points = sorted(
        (observed_day, _profile_value(feature, values))
        for observed_day, values in values_by_day.items()
    )
    if not points:
        return fallback
    before = [point for point in points if point[0] < day]
    after = [point for point in points if point[0] > day]
    kind = _feature_type(feature)
    if kind in {"continuous", "ordinal"} and before and after:
        left_day, left_value = before[-1]
        right_day, right_value = after[0]
        fraction = (day - left_day) / (right_day - left_day)
        prediction = float(left_value) + fraction * (float(right_value) - float(left_value))
        if kind == "ordinal":
            prediction = float(np.clip(np.rint(prediction), 0, 7 if feature == "flow_volume" else 5))
        return prediction

    nearest_distance = min(abs(observed_day - day) for observed_day, _ in points)
    nearest_values = [
        value for observed_day, value in points
        if abs(observed_day - day) == nearest_distance
    ]
    if kind == "categorical":
        return _mode(nearest_values)
    return float(np.median(nearest_values))


def _reference_graph_prediction(
    rows, row_index, feature, query_profile,
    reference_profiles, fit_groups, stats, use_feature_graph,
):
    query = rows[row_index]
    target_day = query["day"]
    group_weights = []
    for group, profile in reference_profiles.items():
        similarity = (
            _profile_similarity(query_profile, profile, feature, stats)
            if use_feature_graph
            else 1.0
        )
        if similarity > 0:
            group_weights.append((group, similarity))
    group_weights.sort(key=lambda item: (-item[1], str(item[0])))
    if use_feature_graph and group_weights:
        cutoff = group_weights[min(NEIGHBOR_COUNT, len(group_weights)) - 1][1]
        group_weights = [
            item for item in group_weights if item[1] >= cutoff - 1e-12
        ]

    candidate_values = []
    candidate_weights = []
    for group, similarity in group_weights:
        day_values = _group_observed_values(rows, fit_groups[group], set(), feature)
        if not day_values:
            continue
        nearest = min(abs(day - target_day) for day in day_values)
        if nearest > MAX_TARGET_DAY_DISTANCE:
            continue
        for day, values in day_values.items():
            if abs(day - target_day) == nearest:
                for value in values:
                    candidate_values.append(value)
                    candidate_weights.append(
                        similarity * math.exp(-nearest / DAY_DISTANCE_SCALE)
                    )

    if not candidate_values:
        return None
    kind = _feature_type(feature)
    if kind == "categorical":
        return _mode(candidate_values, candidate_weights)
    if kind == "ordinal":
        ordered = sorted(zip(candidate_values, candidate_weights), key=lambda item: item[0])
        halfway = sum(weight for _, weight in ordered) / 2.0
        cumulative = 0.0
        for value, weight in ordered:
            cumulative += weight
            if cumulative >= halfway:
                return float(value)
        return float(ordered[-1][0])
    transformed = np.log1p(np.asarray(candidate_values, dtype=np.float64))
    weights = np.asarray(candidate_weights, dtype=np.float64)
    return float(np.expm1(np.average(transformed, weights=weights)))


class HeterogeneousGraphImputer:
    """Masked inductive GNN over feature, daily, temporal, and participant nodes."""

    def __init__(
        self, fit_rows, embedding_dim=24, seed=0, learning_rate=0.01,
        use_participant_edges=True, use_temporal_edges=True,
        features=SELF_REPORT_FIELDS,
    ):
        if embedding_dim < 1:
            raise ValueError("embedding_dim must be positive")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if not fit_rows:
            raise ValueError("fit_rows must not be empty")
        self.fit_rows = fit_rows
        self.embedding_dim = embedding_dim
        self.learning_rate = learning_rate
        self.use_participant_edges = use_participant_edges
        self.use_temporal_edges = use_temporal_edges
        self.features = tuple(features)
        if not self.features or any(
            feature not in SELF_REPORT_FIELDS for feature in self.features
        ):
            raise ValueError("features must be a nonempty supported self-report subset")
        self.stats = _fit_feature_statistics(
            fit_rows, range(len(fit_rows)), features=self.features
        )
        self.category_levels = {
            feature: sorted({
                row["values"][feature]
                for row in fit_rows
                if _present(row["values"][feature])
            })
            for feature in self.features if feature in NOMINAL_FEATURES
        }
        self.category_index = {
            feature: {value: index for index, value in enumerate(levels)}
            for feature, levels in self.category_levels.items()
        }
        rng = np.random.default_rng(seed)
        feature_count = len(self.features)
        scale = 1.0 / math.sqrt(embedding_dim)
        self.feature_embeddings = rng.normal(
            0, scale, size=(feature_count, embedding_dim)
        )
        self.value_embeddings = rng.normal(
            0, scale, size=(feature_count, embedding_dim)
        )
        self.temporal_weights = rng.normal(
            0, scale * 0.1, size=(embedding_dim, embedding_dim)
        )
        self.peer_weights = rng.normal(
            0, scale * 0.1, size=(embedding_dim, embedding_dim)
        )
        self.participant_to_day_weights = rng.normal(
            0, scale * 0.1, size=(embedding_dim, embedding_dim)
        )
        self.category_embeddings = {
            feature: rng.normal(
                0, scale, size=(max(1, len(self.category_levels[feature])), embedding_dim)
            )
            for feature in self.features if feature in NOMINAL_FEATURES
        }
        self.readout_weights = {}
        self.readout_biases = {}
        for feature in self.features:
            kind = _feature_type(feature)
            if kind == "continuous":
                output_count = 1
            elif kind == "ordinal":
                output_count = 8 if feature == "flow_volume" else 6
            else:
                output_count = max(1, len(self.category_levels[feature]))
            self.readout_weights[feature] = rng.normal(
                0, scale * 0.1, size=(embedding_dim, output_count)
            )
            self.readout_biases[feature] = np.zeros(output_count)
        self.training_epochs = 0
        self.training_loss_history = []

    def _observed_mask(self, rows):
        return np.asarray([
            [_present(row["values"][feature]) for feature in self.features]
            for row in rows
        ], dtype=bool)

    def _encode_rows(self, rows, stats=None):
        stats = self.stats if stats is None else stats
        row_count = len(rows)
        feature_count = len(self.features)
        numeric_inputs = np.zeros((row_count, feature_count), dtype=np.float64)
        category_inputs = np.full((row_count, feature_count), -1, dtype=np.int64)
        edge_mask = np.zeros((row_count, feature_count), dtype=bool)
        target_values = np.zeros((row_count, feature_count), dtype=np.float64)
        target_codes = np.full((row_count, feature_count), -1, dtype=np.int64)
        target_mask = np.zeros((row_count, feature_count), dtype=bool)

        for row_index, row in enumerate(rows):
            for feature_index, feature in enumerate(self.features):
                value = row["values"][feature]
                if not _present(value):
                    continue
                kind = _feature_type(feature)
                if kind == "categorical":
                    category = self.category_index[feature].get(value)
                    if category is None:
                        continue
                    category_inputs[row_index, feature_index] = category
                    target_codes[row_index, feature_index] = category
                elif kind == "continuous":
                    transformed = math.log1p(float(value))
                    stat = stats[feature]
                    target_values[row_index, feature_index] = (
                        (transformed - stat["mean"]) / stat["scale"]
                    )
                    numeric_inputs[row_index, feature_index] = (
                        (transformed - stat["mean"]) / stat["scale"]
                    )
                else:
                    target_values[row_index, feature_index] = float(value)
                    numeric_inputs[row_index, feature_index] = (
                        float(value) / stats[feature]["scale"]
                    )
                    target_codes[row_index, feature_index] = int(round(float(value)))
                edge_mask[row_index, feature_index] = True
                target_mask[row_index, feature_index] = True
        return (
            numeric_inputs,
            category_inputs,
            edge_mask,
            target_values,
            target_codes,
            target_mask,
        )

    def _encode_graph(
        self, rows, numeric_inputs, category_inputs, edge_mask,
        fit_participants=None,
    ):
        row_count = numeric_inputs.shape[0]
        feature_count = len(self.features)
        messages = np.zeros(
            (row_count, feature_count, self.embedding_dim), dtype=np.float64
        )
        for feature_index, feature in enumerate(self.features):
            observed = edge_mask[:, feature_index]
            if not observed.any():
                continue
            if _feature_type(feature) == "categorical":
                messages[observed, feature_index] = self.category_embeddings[feature][
                    category_inputs[observed, feature_index]
                ]
            else:
                values = numeric_inputs[observed, feature_index, None]
                messages[observed, feature_index] = (
                    self.feature_embeddings[feature_index]
                    + values * self.value_embeddings[feature_index]
                )
        counts = np.maximum(edge_mask.sum(axis=1), 1)
        day_state = np.tanh(messages.sum(axis=1) / np.sqrt(counts[:, None]))

        participant_indices = {}
        row_participant = np.empty(row_count, dtype=np.int64)
        for row_index, row in enumerate(rows):
            participant = row["participant"]
            if participant not in participant_indices:
                participant_indices[participant] = len(participant_indices)
            row_participant[row_index] = participant_indices[participant]
        participant_count = len(participant_indices)
        participant_initial = np.zeros(
            (participant_count, self.embedding_dim), dtype=np.float64
        )
        participant_row_counts = np.zeros(participant_count, dtype=np.float64)
        np.add.at(participant_initial, row_participant, day_state)
        np.add.at(participant_row_counts, row_participant, 1.0)
        participant_initial /= participant_row_counts[:, None]

        participants = [None] * participant_count
        for participant, index in participant_indices.items():
            participants[index] = participant
        peer_neighbors = {participant: [] for participant in participants}
        peer_aggregate = np.zeros_like(participant_initial)
        participant_state = participant_initial
        if self.use_participant_edges:
            peer_neighbors = _participant_neighbors(
                rows, edge_mask, self.stats, fit_participants, self.features
            )
            for participant, index in participant_indices.items():
                links = peer_neighbors.get(participant, ())
                if links:
                    weights = np.asarray([weight for _, weight in links])
                    peer_indices = [
                        participant_indices[other] for other, _ in links
                    ]
                    peer_aggregate[index] = np.average(
                        participant_initial[peer_indices], axis=0, weights=weights
                    )
            participant_state = np.tanh(
                participant_initial + peer_aggregate @ self.peer_weights
            )

        temporal_neighbors = _temporal_neighbors(rows)
        temporal_aggregate = np.zeros_like(day_state)
        if self.use_temporal_edges:
            for row_index, adjacent in enumerate(temporal_neighbors):
                if adjacent:
                    temporal_aggregate[row_index] = day_state[adjacent].mean(axis=0)

        day_input = day_state.copy()
        if self.use_temporal_edges:
            day_input += temporal_aggregate @ self.temporal_weights
        if self.use_participant_edges:
            day_input += (
                participant_state[row_participant]
                @ self.participant_to_day_weights
            )
        final_day_state = np.tanh(day_input)
        return final_day_state, {
            "counts": counts,
            "day_state": day_state,
            "participant_indices": participant_indices,
            "row_participant": row_participant,
            "participant_state": participant_state,
            "participant_initial": participant_initial,
            "participant_row_counts": participant_row_counts,
            "peer_neighbors": peer_neighbors,
            "peer_aggregate": peer_aggregate,
            "temporal_neighbors": temporal_neighbors,
            "temporal_aggregate": temporal_aggregate,
            "final_day_state": final_day_state,
        }

    def _backprop_encoder(
        self, state_gradient, cache, visible_mask, numeric_inputs, category_inputs,
    ):
        state_gradient = state_gradient * (
            1.0 - cache["final_day_state"] * cache["final_day_state"]
        )
        day_gradient = state_gradient.copy()
        gradients = {
            "feature_embeddings": np.zeros_like(self.feature_embeddings),
            "value_embeddings": np.zeros_like(self.value_embeddings),
            "temporal_weights": np.zeros_like(self.temporal_weights),
            "peer_weights": np.zeros_like(self.peer_weights),
            "participant_to_day_weights": np.zeros_like(
                self.participant_to_day_weights
            ),
        }
        category_gradients = {
            feature: np.zeros_like(self.category_embeddings[feature])
            for feature in self.features if feature in NOMINAL_FEATURES
        }

        if self.use_participant_edges:
            row_participant = cache["row_participant"]
            participant_indices = cache["participant_indices"]
            participant_state = cache["participant_state"]
            participant_state_gradient = np.zeros_like(participant_state)
            np.add.at(participant_state_gradient, row_participant, state_gradient)
            gradients["participant_to_day_weights"] = (
                participant_state[row_participant].T @ state_gradient
            )
            np.add.at(
                participant_state_gradient,
                row_participant,
                state_gradient @ self.participant_to_day_weights.T,
            )
            participant_pre_gradient = participant_state_gradient * (
                1.0 - participant_state * participant_state
            )
            peer_aggregate = cache["peer_aggregate"]
            gradients["peer_weights"] = (
                peer_aggregate.T @ participant_pre_gradient
            )
            participant_initial_gradient = participant_pre_gradient.copy()
            peer_aggregate_gradient = (
                participant_pre_gradient @ self.peer_weights.T
            )
            for participant, participant_index in participant_indices.items():
                links = cache["peer_neighbors"].get(participant, ())
                if not links:
                    continue
                weights = np.asarray([weight for _, weight in links])
                weights = weights / weights.sum()
                for (neighbor, _), weight in zip(links, weights):
                    participant_initial_gradient[
                        participant_indices[neighbor]
                    ] += peer_aggregate_gradient[participant_index] * weight
            participant_initial_gradient /= cache[
                "participant_row_counts"
            ][:, None]
            np.add.at(
                day_gradient,
                row_participant,
                participant_initial_gradient[row_participant],
            )

        if self.use_temporal_edges:
            temporal_aggregate = cache["temporal_aggregate"]
            gradients["temporal_weights"] = temporal_aggregate.T @ state_gradient
            temporal_aggregate_gradient = (
                state_gradient @ self.temporal_weights.T
            )
            for row_index, adjacent in enumerate(cache["temporal_neighbors"]):
                if adjacent:
                    day_gradient[adjacent] += (
                        temporal_aggregate_gradient[row_index] / len(adjacent)
                    )

        day_state = cache["day_state"]
        day_gradient *= 1.0 - day_state * day_state
        normalized_gradient = day_gradient / np.sqrt(cache["counts"][:, None])
        for feature_index, feature in enumerate(self.features):
            selected = visible_mask[:, feature_index]
            if not selected.any():
                continue
            row_gradient = normalized_gradient[selected]
            if _feature_type(feature) == "categorical":
                np.add.at(
                    category_gradients[feature],
                    category_inputs[selected, feature_index],
                    row_gradient,
                )
            else:
                gradients["feature_embeddings"][feature_index] = (
                    row_gradient.sum(axis=0)
                )
                gradients["value_embeddings"][feature_index] = (
                    row_gradient * numeric_inputs[selected, feature_index, None]
                ).sum(axis=0)
        gradients.update({
            f"category:{feature}": category_gradients[feature]
            for feature in self.features if feature in NOMINAL_FEATURES
        })
        return gradients

    @staticmethod
    def _softmax(logits):
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exponentials = np.exp(shifted)
        return exponentials / np.maximum(exponentials.sum(axis=1, keepdims=True), 1e-12)

    def fit(self, epochs=35, mask_rate=0.2):
        if epochs < 1:
            raise ValueError("epochs must be positive")
        if not 0 < mask_rate < 1:
            raise ValueError("mask_rate must be strictly between zero and one")
        rng = np.random.default_rng(2027)
        self.training_loss_history = []
        observed_mask = self._observed_mask(self.fit_rows)
        if not observed_mask.any():
            raise ValueError("training split has no observed feature values")
        for epoch in range(max(1, epochs)):
            artificial_targets = observed_mask & (
                rng.random(observed_mask.shape) < mask_rate
            )
            for row_index in range(len(self.fit_rows)):
                observed_features = np.flatnonzero(observed_mask[row_index])
                if not len(observed_features):
                    continue
                if not artificial_targets[row_index].any():
                    artificial_targets[row_index, rng.choice(observed_features)] = True
                visible_features = observed_features[
                    ~artificial_targets[row_index, observed_features]
                ]
                if len(observed_features) > 1 and not len(visible_features):
                    keep_index = int(rng.choice(observed_features))
                    artificial_targets[row_index, keep_index] = False

            visible_mask = observed_mask & ~artificial_targets
            self.stats = _fit_feature_statistics(
                self.fit_rows, range(len(self.fit_rows)), visible_mask,
                features=self.features,
            )
            (
                numeric_inputs,
                category_inputs,
                _,
                target_values,
                target_codes,
                _,
            ) = self._encode_rows(self.fit_rows)
            state, cache = self._encode_graph(
                self.fit_rows, numeric_inputs, category_inputs, visible_mask
            )
            row_count = len(self.fit_rows)
            state_gradient = np.zeros_like(state)
            weight_gradients = {
                feature: np.zeros_like(self.readout_weights[feature])
                for feature in self.features
            }
            bias_gradients = {
                feature: np.zeros_like(self.readout_biases[feature])
                for feature in self.features
            }
            active_features = [
                feature for index, feature in enumerate(self.features)
                if artificial_targets[:, index].any()
            ]
            if not active_features:
                continue

            feature_losses = []
            for feature_index, feature in enumerate(self.features):
                selected = artificial_targets[:, feature_index]
                if not selected.any():
                    continue
                kind = _feature_type(feature)
                logits = state @ self.readout_weights[feature] + self.readout_biases[feature]
                if kind == "continuous":
                    feature_losses.append(float(np.mean(
                        (logits[selected, 0] - target_values[selected, feature_index]) ** 2
                    )))
                    delta = np.zeros(row_count, dtype=np.float64)
                    delta[selected] = (
                        logits[selected, 0] - target_values[selected, feature_index]
                    ) / int(selected.sum()) / len(active_features)
                    weight_gradients[feature][:, 0] = state.T @ delta
                    bias_gradients[feature][0] = delta.sum()
                    state_gradient += delta[:, None] * self.readout_weights[feature][:, 0]
                else:
                    probabilities = self._softmax(logits)
                    feature_losses.append(float(-np.mean(np.log(np.maximum(
                        probabilities[selected, target_codes[selected, feature_index]],
                        1e-12,
                    )))))
                    delta = np.zeros_like(probabilities)
                    selected_indices = np.flatnonzero(selected)
                    delta[selected_indices] = probabilities[selected_indices]
                    delta[selected_indices, target_codes[selected, feature_index]] -= 1.0
                    delta /= int(selected.sum()) * len(active_features)
                    weight_gradients[feature] = state.T @ delta
                    bias_gradients[feature] = delta.sum(axis=0)
                    state_gradient += delta @ self.readout_weights[feature].T

            self.training_loss_history.append(float(np.mean(feature_losses)))
            encoder_gradients = self._backprop_encoder(
                state_gradient, cache, visible_mask, numeric_inputs, category_inputs
            )

            parameters = [
                ("feature_embeddings", self.feature_embeddings,
                 encoder_gradients["feature_embeddings"]),
                ("value_embeddings", self.value_embeddings,
                 encoder_gradients["value_embeddings"]),
                ("temporal_weights", self.temporal_weights,
                 encoder_gradients["temporal_weights"]),
                ("peer_weights", self.peer_weights,
                 encoder_gradients["peer_weights"]),
                ("participant_to_day_weights", self.participant_to_day_weights,
                 encoder_gradients["participant_to_day_weights"]),
            ]
            parameters.extend(
                (f"category:{feature}", self.category_embeddings[feature],
                 encoder_gradients[f"category:{feature}"])
                for feature in self.features if feature in NOMINAL_FEATURES
            )
            parameters.extend(
                (f"readout:{feature}", self.readout_weights[feature],
                 weight_gradients[feature])
                for feature in self.features
            )
            parameters.extend(
                (f"bias:{feature}", self.readout_biases[feature],
                 bias_gradients[feature])
                for feature in self.features
            )
            if epoch == 0:
                moments = {
                    name: (np.zeros_like(parameter), np.zeros_like(parameter))
                    for name, parameter, _ in parameters
                }
            for name, parameter, gradient in parameters:
                first, second = moments[name]
                first[:] = 0.9 * first + 0.1 * gradient
                second[:] = 0.999 * second + 0.001 * gradient ** 2
                corrected_first = first / (1.0 - 0.9 ** (epoch + 1))
                corrected_second = second / (1.0 - 0.999 ** (epoch + 1))
                parameter -= self.learning_rate * corrected_first / (
                    np.sqrt(corrected_second) + 1e-8
                )
            self.training_epochs = epoch + 1
        return self

    def predict(self, rows, hidden=()):
        offset = len(self.fit_rows)
        combined_rows = self.fit_rows + rows
        (
            numeric_inputs,
            category_inputs,
            observed_mask,
            _,
            _,
            _,
        ) = self._encode_rows(combined_rows)
        visible_mask = observed_mask.copy()
        for row_index, feature in hidden:
            if feature in self.features:
                visible_mask[
                    offset + row_index, self.features.index(feature)
                ] = False
        fit_participants = {row["participant"] for row in self.fit_rows}
        state, _ = self._encode_graph(
            combined_rows,
            numeric_inputs,
            category_inputs,
            visible_mask,
            fit_participants=fit_participants,
        )
        return self._decode_predictions(state[offset:])

    def predict_training(self):
        """Impute fit rows from a fit-only graph without duplicating them."""
        (
            numeric_inputs,
            category_inputs,
            observed_mask,
            _,
            _,
            _,
        ) = self._encode_rows(self.fit_rows)
        fit_participants = {row["participant"] for row in self.fit_rows}
        state, _ = self._encode_graph(
            self.fit_rows,
            numeric_inputs,
            category_inputs,
            observed_mask,
            fit_participants=fit_participants,
        )
        return self._decode_predictions(state)

    def _decode_predictions(self, state):
        predictions = []
        for row_index in range(len(state)):
            row_predictions = {}
            for feature_index, feature in enumerate(self.features):
                logits = (
                    state[row_index:row_index + 1] @ self.readout_weights[feature]
                    + self.readout_biases[feature]
                )
                kind = _feature_type(feature)
                if kind == "continuous":
                    transformed = (
                        logits[0, 0] * self.stats[feature]["scale"]
                        + self.stats[feature]["mean"]
                    )
                    transformed = float(np.clip(
                        transformed,
                        0.0,
                        math.log1p(self.stats[feature]["max"]),
                    ))
                    row_predictions[feature] = float(np.expm1(transformed))
                elif kind == "ordinal":
                    row_predictions[feature] = int(np.argmax(logits[0]))
                else:
                    category = int(np.argmax(logits[0]))
                    levels = self.category_levels[feature]
                    row_predictions[feature] = levels[category] if levels else None
            predictions.append(row_predictions)
        return predictions


def _balanced_accuracy(actual, predicted):
    recalls = []
    for label in set(actual):
        positions = [index for index, value in enumerate(actual) if value == label]
        recalls.append(sum(predicted[index] == label for index in positions) / len(positions))
    return float(np.mean(recalls)) if recalls else None


def _macro_f1(actual, predicted):
    labels = set(actual) | set(predicted)
    scores = []
    for label in labels:
        true_positive = sum(a == label and p == label for a, p in zip(actual, predicted))
        false_positive = sum(a != label and p == label for a, p in zip(actual, predicted))
        false_negative = sum(a == label and p != label for a, p in zip(actual, predicted))
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(2 * true_positive / denominator if denominator else 0.0)
    return float(np.mean(scores)) if scores else None


def _participant_metrics(feature, actual, predicted):
    kind = _feature_type(feature)
    if kind == "continuous":
        errors = np.asarray(predicted, dtype=np.float64) - np.asarray(actual, dtype=np.float64)
        return {
            "mae": float(np.mean(np.abs(errors))),
            "rmse": float(np.sqrt(np.mean(errors ** 2))),
        }
    if kind == "ordinal":
        return {
            "ordinal_mae": float(np.mean(np.abs(
                np.asarray(predicted, dtype=np.float64)
                - np.asarray(actual, dtype=np.float64)
            ))),
            "macro_f1": _macro_f1(actual, predicted),
            "balanced_accuracy": _balanced_accuracy(actual, predicted),
        }
    return {
        "macro_f1": _macro_f1(actual, predicted),
        "balanced_accuracy": _balanced_accuracy(actual, predicted),
    }


def _aggregate_participant_metrics(records, feature):
    by_participant = defaultdict(lambda: {"actual": [], "predicted": [], "targets": 0})
    for participant, actual, predicted in records:
        group = by_participant[participant]
        group["actual"].append(actual)
        group["predicted"].append(predicted)
        group["targets"] += 1
    participant_metrics = [
        _participant_metrics(feature, group["actual"], group["predicted"])
        for group in by_participant.values()
    ]
    metric_names = sorted(set(chain.from_iterable(
        metrics.keys() for metrics in participant_metrics
    )))
    return {
        "participants": len(participant_metrics),
        "targets": sum(group["targets"] for group in by_participant.values()),
        "metrics": {
            metric: {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            }
            for metric in metric_names
            for values in [[item[metric] for item in participant_metrics if metric in item]]
            if values
        },
    }


def _self_report_only_rows(rows):
    """Create predictor-side records that cannot carry hormone labels."""
    return [
        {
            "participant": row["participant"],
            "interval": row["interval"],
            "day": row["day"],
            "values": {
                feature: row["values"][feature]
                for feature in SELF_REPORT_INPUT_FIELDS
            },
        }
        for row in rows
    ]


def _fit_self_report_fills(rows):
    fills = {}
    categories = {}
    for feature in SELF_REPORT_INPUT_FIELDS:
        values = [
            row["values"][feature]
            for row in rows
            if _present(row["values"][feature])
        ]
        if feature in NOMINAL_FEATURES:
            fills[feature] = _mode(values)
            categories[feature] = tuple(sorted(set(values)))
        else:
            max_rank = 7 if feature == "flow_volume" else 5
            fills[feature] = (
                int(np.clip(np.rint(np.median(values)), 0, max_rank))
                if values else 0
            )
    return fills, categories


def _make_self_report_design(rows, filled_values, categories):
    """Encode ordinal values, train-vocabulary one-hot categories, and null flags."""
    matrix = []
    for row, filled in zip(rows, filled_values):
        encoded = []
        for feature in SELF_REPORT_INPUT_FIELDS:
            value = filled[feature]
            if feature in NOMINAL_FEATURES:
                encoded.extend(float(value == level) for level in categories[feature])
            else:
                encoded.append(float(value))
        encoded.extend(
            float(not _present(row["values"][feature]))
            for feature in SELF_REPORT_INPUT_FIELDS
        )
        matrix.append(encoded)
    return np.asarray(matrix, dtype=np.float64)


def _fill_self_reports(rows, fills, predictions=None):
    filled = []
    for row_index, row in enumerate(rows):
        values = {}
        for feature in SELF_REPORT_INPUT_FIELDS:
            value = row["values"][feature]
            if not _present(value) and predictions is not None:
                value = predictions[row_index].get(feature)
            if not _present(value):
                value = fills[feature]
            values[feature] = value
        filled.append(values)
    return filled


def _ridge_predict(train_x, train_y, test_x, alpha=10.0):
    """Fit fixed-alpha ridge on log target with training-only X standardization."""
    means = train_x.mean(axis=0)
    scales = train_x.std(axis=0)
    scales[scales < 1e-8] = 1.0
    train_scaled = (train_x - means) / scales
    test_scaled = (test_x - means) / scales
    target = np.log1p(np.asarray(train_y, dtype=np.float64))
    target_mean = float(target.mean())
    centered_target = target - target_mean
    coefficients = np.linalg.solve(
        train_scaled.T @ train_scaled
        + alpha * np.eye(train_scaled.shape[1]),
        train_scaled.T @ centered_target,
    )
    log_predictions = test_scaled @ coefficients + target_mean
    return np.maximum(0.0, np.expm1(log_predictions))


def _prediction_designs(fit_rows, test_rows, model, fills, categories):
    train_predictions = model.predict_training()
    test_predictions = model.predict(test_rows)
    train_filled = _fill_self_reports(fit_rows, fills)
    test_filled = _fill_self_reports(test_rows, fills)
    train_gnn_filled = _fill_self_reports(fit_rows, fills, train_predictions)
    test_gnn_filled = _fill_self_reports(test_rows, fills, test_predictions)
    return {
        "train_median_mode": _make_self_report_design(
            fit_rows, train_filled, categories
        ),
        "gnn_imputed": _make_self_report_design(
            fit_rows, train_gnn_filled, categories
        ),
    }, {
        "train_median_mode": _make_self_report_design(
            test_rows, test_filled, categories
        ),
        "gnn_imputed": _make_self_report_design(
            test_rows, test_gnn_filled, categories
        ),
    }


def _mean_participant_mae(records):
    errors = defaultdict(list)
    for participant, actual, predicted in records:
        errors[participant].append(abs(float(actual) - float(predicted)))
    return float(np.mean([
        np.mean(participant_errors) for participant_errors in errors.values()
    ])) if errors else float("inf")


def _select_gnn_architecture(
    source_rows, input_rows, fit_indices, seed, inner_folds, gnn_epochs,
    ridge_alpha, architecture_configs,
):
    """Choose architecture using nested participant-held-out predictions only."""
    fit_participants = sorted({
        source_rows[index]["participant"] for index in fit_indices
    })
    validation_folds = _folds(fit_participants, inner_folds, seed)
    score_records = {
        config["name"]: {
            target: {"baseline": [], "gnn": []}
            for target in HORMONE_TARGETS
        }
        for config in architecture_configs
    }
    for inner_fold, validation_participants in enumerate(validation_folds):
        inner_fit_indices = [
            index for index in fit_indices
            if source_rows[index]["participant"] not in validation_participants
        ]
        inner_validation_indices = [
            index for index in fit_indices
            if source_rows[index]["participant"] in validation_participants
        ]
        inner_fit_rows = [input_rows[index] for index in inner_fit_indices]
        inner_validation_rows = [
            input_rows[index] for index in inner_validation_indices
        ]
        fills, categories = _fit_self_report_fills(inner_fit_rows)
        train_targets = {
            target: np.asarray([
                source_rows[index]["values"][target]
                for index in inner_fit_indices
            ], dtype=object)
            for target in HORMONE_TARGETS
        }
        train_observed = {
            target: np.asarray([
                _present(value) for value in values
            ], dtype=bool)
            for target, values in train_targets.items()
        }
        validation_targets = {
            target: [
                (local, source_rows[index]["participant"],
                 source_rows[index]["values"][target])
                for local, index in enumerate(inner_validation_indices)
                if _present(source_rows[index]["values"][target])
            ]
            for target in HORMONE_TARGETS
        }

        for config in architecture_configs:
            model = HeterogeneousGraphImputer(
                inner_fit_rows,
                embedding_dim=config["embedding_dim"],
                seed=seed + inner_fold,
                use_participant_edges=config["use_participant_edges"],
                use_temporal_edges=config["use_temporal_edges"],
                features=SELF_REPORT_INPUT_FIELDS,
            ).fit(epochs=gnn_epochs)
            train_designs, validation_designs = _prediction_designs(
                inner_fit_rows, inner_validation_rows, model, fills, categories
            )
            for target in HORMONE_TARGETS:
                observed = train_observed[target]
                if not observed.any() or not validation_targets[target]:
                    continue
                train_y = np.asarray(train_targets[target][observed], dtype=float)
                target_entries = validation_targets[target]
                validation_local = [entry[0] for entry in target_entries]
                participants = [entry[1] for entry in target_entries]
                actual = [float(entry[2]) for entry in target_entries]
                for condition, condition_key in (
                    ("train_median_mode", "baseline"),
                    ("gnn_imputed", "gnn"),
                ):
                    predictions = _ridge_predict(
                        train_designs[condition][observed],
                        train_y,
                        validation_designs[condition][validation_local],
                        alpha=ridge_alpha,
                    )
                    score_records[config["name"]][target][condition_key].extend(
                        (participant, observed_value, float(prediction))
                        for participant, observed_value, prediction in zip(
                            participants, actual, predictions
                        )
                    )

    scores = {}
    for config in architecture_configs:
        per_target_ratios = []
        for target in HORMONE_TARGETS:
            baseline_error = _mean_participant_mae(
                score_records[config["name"]][target]["baseline"]
            )
            gnn_error = _mean_participant_mae(
                score_records[config["name"]][target]["gnn"]
            )
            if not math.isfinite(baseline_error) or baseline_error <= 0:
                raise ValueError("inner validation baseline has no usable target support")
            if not math.isfinite(gnn_error):
                raise ValueError("inner validation GNN has no usable target support")
            per_target_ratios.append(gnn_error / baseline_error)
        scores[config["name"]] = float(np.mean(per_target_ratios))
    selected_name = min(scores, key=lambda name: (scores[name], name))
    selected = next(config for config in architecture_configs
                    if config["name"] == selected_name)
    return selected, scores


def run_hormone_prediction_cv(
    archive_path, folds=5, seed=41, gnn_epochs=35, ridge_alpha=10.0,
    inner_folds=3, architecture_configs=None, include_pdg_exploratory=False,
):
    """Nested participant-CV architecture search for hormone prediction."""
    if folds < 2:
        raise ValueError("outer folds must be at least two")
    if inner_folds < 2:
        raise ValueError("inner folds must be at least two")
    if gnn_epochs < 1 or ridge_alpha <= 0:
        raise ValueError("GNN epochs and ridge alpha must be positive")
    if architecture_configs is None:
        architecture_configs = [
            {
                "name": "full_dim12",
                "embedding_dim": 12,
                "use_participant_edges": True,
                "use_temporal_edges": True,
            },
            {
                "name": "full_dim24",
                "embedding_dim": 24,
                "use_participant_edges": True,
                "use_temporal_edges": True,
            },
            {
                "name": "no_participant_edges_dim24",
                "embedding_dim": 24,
                "use_participant_edges": False,
                "use_temporal_edges": True,
            },
            {
                "name": "no_temporal_edges_dim24",
                "embedding_dim": 24,
                "use_participant_edges": True,
                "use_temporal_edges": False,
            },
            {
                "name": "feature_only_dim24",
                "embedding_dim": 24,
                "use_participant_edges": False,
                "use_temporal_edges": False,
            },
        ]
    if len(architecture_configs) < 1:
        raise ValueError("architecture search requires at least one configuration")
    if len({config["name"] for config in architecture_configs}) != len(architecture_configs):
        raise ValueError("architecture names must be unique")
    for config in architecture_configs:
        if (
            config["embedding_dim"] < 1
            or type(config["use_participant_edges"]) is not bool
            or type(config["use_temporal_edges"]) is not bool
        ):
            raise ValueError("invalid GNN architecture configuration")
    dataset = load_daily_data(archive_path)
    source_rows = dataset["rows"]
    prediction_targets = HORMONE_TARGETS + (
        ("pdg",) if include_pdg_exploratory else ()
    )
    input_rows = _self_report_only_rows(source_rows)
    participants = sorted({row["participant"] for row in source_rows})
    test_folds = _folds(participants, folds, seed)
    records = {
        target: {"train_median_mode": [], "tuned_gnn_imputed": []}
        for target in prediction_targets
    }
    architecture_selections = Counter()
    selected_dimensions = Counter()
    for fold_number, test_participants in enumerate(test_folds):
        fit_indices = [
            index for index, row in enumerate(source_rows)
            if row["participant"] not in test_participants
        ]
        test_indices = [
            index for index, row in enumerate(source_rows)
            if row["participant"] in test_participants
        ]
        fit_rows = [input_rows[index] for index in fit_indices]
        test_rows = [input_rows[index] for index in test_indices]
        train_fills, categories = _fit_self_report_fills(fit_rows)
        selected_architecture, _ = _select_gnn_architecture(
            source_rows,
            input_rows,
            fit_indices,
            seed + 1009 * (fold_number + 1),
            inner_folds,
            gnn_epochs,
            ridge_alpha,
            architecture_configs,
        )
        architecture_selections[selected_architecture["name"]] += 1
        selected_dimensions[str(selected_architecture["embedding_dim"])] += 1
        gnn = HeterogeneousGraphImputer(
            fit_rows,
            embedding_dim=selected_architecture["embedding_dim"],
            seed=seed + fold_number,
            use_participant_edges=selected_architecture["use_participant_edges"],
            use_temporal_edges=selected_architecture["use_temporal_edges"],
            features=SELF_REPORT_INPUT_FIELDS,
        ).fit(epochs=gnn_epochs)
        train_designs, test_designs = _prediction_designs(
            fit_rows, test_rows, gnn, train_fills, categories
        )
        for target in prediction_targets:
            train_target = np.asarray([
                source_rows[index]["values"][target]
                for index in fit_indices
            ], dtype=object)
            train_observed = np.asarray([
                _present(value) for value in train_target
            ], dtype=bool)
            if not train_observed.any():
                continue
            test_observed_local = [
                local for local, source_index in enumerate(test_indices)
                if _present(source_rows[source_index]["values"][target])
            ]
            if not test_observed_local:
                continue
            train_y = np.asarray(train_target[train_observed], dtype=np.float64)
            actual = [
                float(source_rows[test_indices[local]]["values"][target])
                for local in test_observed_local
            ]
            participants_for_targets = [
                source_rows[test_indices[local]]["participant"]
                for local in test_observed_local
            ]
            for condition, design_condition in (
                ("train_median_mode", "train_median_mode"),
                ("tuned_gnn_imputed", "gnn_imputed"),
            ):
                prediction = _ridge_predict(
                    train_designs[design_condition][train_observed],
                    train_y,
                    test_designs[design_condition][test_observed_local],
                    alpha=ridge_alpha,
                )
                records[target][condition].extend(
                    (participant, observed, float(estimated))
                    for participant, observed, estimated in zip(
                        participants_for_targets, actual, prediction
                    )
                )

    target_results = {}
    target_support = {}
    for target in prediction_targets:
        observed_rows = [
            row for row in source_rows if _present(row["values"][target])
        ]
        observed_by_participant = Counter(
            row["participant"] for row in observed_rows
        )
        target_support[target] = {
            "observed_daily_rows": len(observed_rows),
            "daily_row_coverage_percent": (
                100.0 * len(observed_rows) / len(source_rows)
                if source_rows else 0.0
            ),
            "participants_with_observations": len(observed_by_participant),
            "participant_coverage_percent": (
                100.0 * len(observed_by_participant) / len(participants)
                if participants else 0.0
            ),
        }
        target_results[target] = {
            condition: _aggregate_participant_metrics(values, target)
            for condition, values in records[target].items()
        }
        condition_rows = {
            target_results[target][condition]["targets"]
            for condition in records[target]
        }
        if len(condition_rows) != 1:
            raise RuntimeError("prediction conditions do not share held-out target rows")
    return {
        "evaluation": {
            "participant_count": dataset["participant_count"],
            "daily_row_count": dataset["row_count"],
            "folds": folds,
            "seed": seed,
            "gnn_epochs": gnn_epochs,
            "inner_participant_folds": inner_folds,
            "architecture_selection_targets": list(HORMONE_TARGETS),
            "exploratory_targets": ["pdg"] if include_pdg_exploratory else [],
            "architecture_search": [
                {
                    "name": config["name"],
                    "embedding_dim": config["embedding_dim"],
                    "participant_edges": config["use_participant_edges"],
                    "temporal_edges": config["use_temporal_edges"],
                }
                for config in architecture_configs
            ],
            "selected_architecture_counts": dict(architecture_selections),
            "selected_embedding_dimension_counts": dict(selected_dimensions),
            "ridge_alpha": ridge_alpha,
            "target_transform": "log1p fit; inverse-transformed predictions scored on original scale",
            "target_measurement_note": (
                "device-measured wearable hormone values, not independently lab-validated"
            ),
            "input_features": list(SELF_REPORT_INPUT_FIELDS),
            "excluded_predictor_columns": ["lh", "estrogen", "pdg", "phase"],
            "participant_identifier_policy": (
                "used only for grouped folds, graph grouping, and participant-equal "
                "metric aggregation; never encoded as a model feature or embedding"
            ),
            "same_observed_held_out_targets_for_all_conditions": True,
            "pdg_note": (
                "exploratory only; sparse daily coverage, excluded from architecture "
                "selection which uses LH and estrogen"
                if include_pdg_exploratory else None
            ),
            "target_support": target_support,
            "conditions": list(records[HORMONE_TARGETS[0]]),
        },
        "targets": target_results,
    }


def run_cross_validation(
    archive_path, folds=5, seed=41, mask_rate=0.2, gnn_epochs=35,
    embedding_dim=24,
):
    """Evaluate train-only imputers on participant-held-out masked observations."""
    if not 0 < mask_rate < 1:
        raise ValueError("mask_rate must be strictly between zero and one")
    if gnn_epochs < 1:
        raise ValueError("gnn_epochs must be positive")
    if embedding_dim < 1:
        raise ValueError("embedding_dim must be positive")
    dataset = load_daily_data(archive_path)
    rows = dataset["rows"]
    participants = sorted({row["participant"] for row in rows})
    test_folds = _folds(participants, folds, seed)
    all_group_rows = _group_rows(rows)
    results = {
        pattern: {
            baseline: {feature: [] for feature in SELF_REPORT_FIELDS}
            for baseline in BASELINES
        }
        for pattern in MASK_PATTERNS
    }
    hidden_counts = {pattern: Counter() for pattern in MASK_PATTERNS}

    for fold_number, test_participants in enumerate(test_folds):
        fit_indices = [
            index for index, row in enumerate(rows)
            if row["participant"] not in test_participants
        ]
        test_indices = [
            index for index, row in enumerate(rows)
            if row["participant"] in test_participants
        ]
        fit_rows = [rows[index] for index in fit_indices]
        fit_indices_by_group = defaultdict(list)
        for index in fit_indices:
            row = rows[index]
            fit_indices_by_group[(row["participant"], row["interval"])].append(index)
        fit_groups = dict(fit_indices_by_group)
        train_stats = _fit_feature_statistics(rows, fit_indices)
        reference_profiles = _build_profiles(rows, fit_indices, set(), False)
        graph_models = {
            "heterogeneous_gnn": (True, True),
            "gnn_without_participant_edges": (False, True),
            "gnn_without_temporal_edges": (True, False),
            "gnn_feature_only": (False, False),
        }
        graph_models = {
            name: HeterogeneousGraphImputer(
                fit_rows,
                embedding_dim=embedding_dim,
                seed=seed + fold_number,
                use_participant_edges=use_participants,
                use_temporal_edges=use_temporal,
            ).fit(epochs=gnn_epochs, mask_rate=mask_rate)
            for name, (use_participants, use_temporal) in graph_models.items()
        }
        test_rows = [rows[index] for index in test_indices]
        test_local_indices = {index: local for local, index in enumerate(test_indices)}
        test_index_set = set(test_indices)
        test_groups = {
            group: [index for index in indices if index in test_index_set]
            for group, indices in all_group_rows.items()
        }

        for pattern_number, pattern in enumerate(MASK_PATTERNS):
            hidden = make_mask(
                rows,
                pattern,
                mask_rate,
                seed + fold_number * 1009 + pattern_number * 100003,
            )
            target_indices = [
                index for index in test_indices
                if any((index, feature) in hidden for feature in SELF_REPORT_FIELDS)
            ]
            local_hidden = {
                (test_local_indices[index], feature)
                for index, feature in hidden
                if index in test_local_indices
            }
            graph_predictions = {
                name: model.predict(test_rows, local_hidden)
                for name, model in graph_models.items()
            }
            query_profiles = _build_profiles(rows, test_indices, hidden, True)
            global_predictions = {
                feature: _global_prediction(feature, fit_rows)
                for feature in SELF_REPORT_FIELDS
            }
            for row_index in target_indices:
                row = rows[row_index]
                group = (row["participant"], row["interval"])
                query_profile = query_profiles[group]
                for feature in SELF_REPORT_FIELDS:
                    if (row_index, feature) not in hidden:
                        continue
                    actual = row["values"][feature]
                    hidden_counts[pattern][feature] += 1
                    global_prediction = global_predictions[feature]
                    if global_prediction is None:
                        continue

                    temporal_prediction = _temporal_prediction(
                        rows,
                        test_groups[group],
                        hidden,
                        row_index,
                        feature,
                        global_prediction,
                    )
                    profile_without_target = dict(query_profile)
                    profile_without_target[feature] = None
                    profile_graph_prediction = _reference_graph_prediction(
                        rows, row_index, feature,
                        profile_without_target, reference_profiles, fit_groups,
                        train_stats, use_feature_graph=True,
                    )
                    temporal_graph_prediction = _reference_graph_prediction(
                        rows, row_index, feature,
                        profile_without_target, reference_profiles, fit_groups,
                        train_stats, use_feature_graph=False,
                    )
                    predictions = {
                        "training_median_mode": global_prediction,
                        "within_participant_temporal": temporal_prediction,
                        "temporal_neighbor_baseline": (
                            temporal_graph_prediction
                            if temporal_graph_prediction is not None else global_prediction
                        ),
                        "participant_profile_neighbor": (
                            profile_graph_prediction
                            if profile_graph_prediction is not None else global_prediction
                        ),
                    }
                    for model_name, model_predictions in graph_predictions.items():
                        predictions[model_name] = model_predictions[
                            test_local_indices[row_index]
                        ][feature]
                    for baseline, predicted in predictions.items():
                        results[pattern][baseline][feature].append(
                            (row["participant"], actual, predicted)
                        )

    summary = {
        "evaluation": {
            "participant_count": dataset["participant_count"],
            "row_count": dataset["row_count"],
            "folds": folds,
            "mask_rate": mask_rate,
            "seed": seed,
            "gnn_epochs": gnn_epochs,
            "embedding_dim": embedding_dim,
            "scored_observed_targets_only": True,
            "participant_level_split": True,
            "aggregation": "mean and sample standard deviation across participants",
            "prediction_labels": "none",
            "graph_architecture": (
                "shared inductive encoder with typed feature-to-day, consecutive-day, "
                "daily-to-participant, and visible-profile participant-peer messages"
            ),
            "held_out_peer_policy": "held-out participants connect only to fit participants",
            "training_mask_policy": (
                "artificial targets excluded from feature edges, peer profiles, "
                "and per-epoch normalization"
            ),
        },
        "patterns": {},
    }
    for pattern in MASK_PATTERNS:
        pattern_summary = {
            "hidden_target_counts": dict(hidden_counts[pattern]),
            "baselines": {},
        }
        for baseline in BASELINES:
            pattern_summary["baselines"][baseline] = {
                feature: _aggregate_participant_metrics(
                    results[pattern][baseline][feature], feature
                )
                for feature in SELF_REPORT_FIELDS
            }
        summary["patterns"][pattern] = pattern_summary
    return summary


def to_markdown(summary):
    """Format aggregate-only metrics without exposing any row-level state."""
    metadata = summary["evaluation"]
    lines = [
        "# mcPHASES daily self-report imputation",
        "",
        "Aggregate-only participant-held-out evaluation; no participant identifiers "
        "or per-participant results are emitted.",
        "",
        f"- Participants: {metadata['participant_count']}",
        f"- Daily rows: {metadata['row_count']}",
        f"- Participant-level folds: {metadata['folds']}",
        f"- Mask rate: {metadata['mask_rate']:.0%}",
        f"- Seed: {metadata['seed']}; GNN epochs: {metadata['gnn_epochs']}; "
        f"embedding dimension: {metadata['embedding_dim']}",
        "- Metrics are first calculated per participant, then summarized as mean ± "
        "sample standard deviation across participants.",
        "- Compared methods: training median/mode, within-participant temporal "
        "interpolation, temporal-only and feature-profile neighbor baselines, "
        "a heterogeneous GNN, and ablations without participant edges, without "
        "temporal edges, and without either graph relation.",
        "- Targets are observed cells masked synthetically; null and absent values "
        "are not treated as zeros or scored.",
        "- Graph messages: visible typed feature values -> daily nodes; only "
        "consecutive calendar days within participant/interval share temporal "
        "edges; daily nodes pool to participant nodes; participant nodes aggregate "
        "visible-profile peers; peer-updated participant states and temporal "
        "messages return to daily nodes before the typed output heads. The shared "
        "encoder learns no participant-ID embeddings.",
        "- Held-out participants link only to fit participants at inference; "
        "held-out peers never link to each other. Train-time artificial targets "
        "are excluded from feature edges, peer profiles, and per-epoch scaling.",
        "- GNN ablations remove participant edges, remove temporal edges, or remove "
        "both graph relations.",
        "- `phase` is excluded as both predictor and target. No outcome or "
        "pregnancy prediction is performed.",
        "",
        "## Aggregate findings",
        "",
        "This report evaluates the multi-relational model described above, "
        "superseding the earlier feature-pooling-only prototype. For each feature, "
        "the primary metric is MAE for continuous values, ordinal MAE for ordered "
        "responses, and macro-F1 for nominal responses. Ties are counted for each "
        "method.",
        "",
    ]
    for pattern, result in summary["patterns"].items():
        wins = Counter()
        unique_wins = Counter()
        for feature in SELF_REPORT_FIELDS:
            kind = _feature_type(feature)
            metric = (
                "mae" if kind == "continuous"
                else "ordinal_mae" if kind == "ordinal"
                else "macro_f1"
            )
            values = {
                baseline: result["baselines"][baseline][feature]["metrics"][metric]["mean"]
                for baseline in BASELINES
            }
            best = min(values.values()) if metric != "macro_f1" else max(values.values())
            winners = [
                baseline for baseline, value in values.items()
                if math.isclose(value, best, rel_tol=1e-12, abs_tol=1e-12)
            ]
            for baseline in winners:
                wins[baseline] += 1
            if len(winners) == 1:
                unique_wins[winners[0]] += 1
        lines.append(
            f"- {pattern.replace('_', ' ').title()}: "
            f"within-participant temporal interpolation was best or tied-best on "
            f"{wins['within_participant_temporal']}/{len(SELF_REPORT_FIELDS)} "
            f"features; the full GNN was uniquely best on "
            f"{unique_wins['heterogeneous_gnn']}/{len(SELF_REPORT_FIELDS)} "
            f"and tied for best on "
            f"{wins['heterogeneous_gnn'] - unique_wins['heterogeneous_gnn']}."
        )
    lines.extend([
        "",
        "These scores compare reconstruction of artificially masked observed "
        "values only. They do not establish recovery of naturally missing values "
        "or clinical utility.",
        "",
    ])
    for pattern, result in summary["patterns"].items():
        lines.extend([
            f"## {pattern.replace('_', ' ').title()}",
            "",
            "| Feature | Type | Targets | Participants | Baseline | Metrics |",
            "|---|---|---:|---:|---|---|",
        ])
        for feature in SELF_REPORT_FIELDS:
            for baseline in BASELINES:
                stats = result["baselines"][baseline][feature]
                metric_text = "; ".join(
                    f"{name}: {values['mean']:.4g} ± {values['std']:.4g}"
                    for name, values in stats["metrics"].items()
                ) or "n/a"
                lines.append(
                    f"| `{feature}` | {_feature_type(feature)} | "
                    f"{stats['targets']} | {stats['participants']} | "
                    f"{baseline} | {metric_text} |"
                )
        lines.extend([
            "",
            "Targets hidden for scoring by feature: "
            + ", ".join(
                f"`{feature}` {count}"
                for feature, count in result["hidden_target_counts"].items()
            ),
            "",
        ])
    return "\n".join(lines)


def hormone_prediction_to_markdown(summary):
    metadata = summary["evaluation"]
    includes_pdg = "pdg" in summary["targets"]
    lines = [
        "# Predicting device-measured hormones from self-reported inputs",
        "",
        "Aggregate-only participant-held-out evaluation. All conditions use the "
        "same observed held-out hormone rows; no identifiers or row-level "
        "predictions are emitted.",
        "",
        f"- Participants: {metadata['participant_count']}",
        f"- Daily rows: {metadata['daily_row_count']}",
        f"- Participant-level folds: {metadata['folds']}",
        f"- GNN: {metadata['gnn_epochs']} epochs; nested inner-CV selected from "
        f"{len(metadata['architecture_search'])} architecture configurations",
        f"- Selected architecture counts across outer folds: "
        f"{metadata['selected_architecture_counts']}",
        f"- Supervised ridge alpha: {metadata['ridge_alpha']}",
        f"- Target fit: {metadata['target_transform']}",
        "- Predictors: self-reported flow volume/color, appetite, exercise level, "
        "symptoms, and original missingness indicators only.",
        "- LH, estrogen, PdG, and `phase` are stripped before imputer fitting and "
        "predictor design. Participant identifiers only define CV/graph grouping "
        "and participant-level metrics; no identifier values or embeddings are "
        "features.",
        "- Hormone targets are device-measured wearable values, not independently "
        "lab-validated ground truth.",
        (
            "- PdG is exploratory only because daily coverage is sparse; it is "
            "scored on the same held-out participant folds but does not influence "
            "architecture selection."
            if includes_pdg else
            "- PdG is excluded because daily coverage is sparse; use "
            "`--include-pdg-exploratory` to add it without changing architecture "
            "selection."
        ),
        "- Architecture selection uses inner participant-held-out CV within each "
        "outer training partition, minimizing the average LH/estrogen "
        "participant-equal validation MAE ratio versus median/mode filling. The "
        "fixed ridge model and alpha are not tuned; PdG does not affect selection.",
        "- Search varies embedding dimension (12 vs 24) and removes participant "
        "and/or temporal message relations. Outer test participants do not affect "
        "architecture selection.",
        "- Metrics are computed per participant, then summarized as mean ± sample "
        "standard deviation across participants; units are the original hormone "
        "scale.",
        "",
        "## Target coverage",
        "",
        "| Target | Observed daily rows | Daily-row coverage | Participants with observations | Participant coverage |",
        "|---|---:|---:|---:|---:|",
    ]
    for target, support in metadata["target_support"].items():
        lines.append(
            f"| `{target}` | {support['observed_daily_rows']} | "
            f"{support['daily_row_coverage_percent']:.1f}% | "
            f"{support['participants_with_observations']} | "
            f"{support['participant_coverage_percent']:.1f}% |"
        )
    lines.extend([
        "",
        "## Results",
        "",
        "| Target | Condition | Observed held-out targets | Participants | MAE | RMSE |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for target, conditions in summary["targets"].items():
        target_counts = {result["targets"] for result in conditions.values()}
        participant_counts = {result["participants"] for result in conditions.values()}
        if len(target_counts) != 1 or len(participant_counts) != 1:
            raise ValueError("prediction conditions do not share held-out targets")
        for condition in ("train_median_mode", "tuned_gnn_imputed"):
            result = conditions[condition]
            metrics = result["metrics"]
            lines.append(
                f"| `{target}` | {condition} | {result['targets']} | "
                f"{result['participants']} | "
                f"{metrics['mae']['mean']:.4g} ± {metrics['mae']['std']:.4g} | "
                f"{metrics['rmse']['mean']:.4g} ± {metrics['rmse']['std']:.4g} |"
            )
    lines.extend([
        "",
        "These results measure held-out association/prediction of device-recorded "
        "hormone values from self-reports; they do not establish clinical "
        "prediction, causal relationships, lab validity, or recovery of naturally "
        "missing inputs.",
        "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Run local participant-held-out mcPHASES imputation evaluation."
    )
    parser.add_argument("archive", type=Path, help="Local credentialed mcPHASES ZIP")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--mask-rate", type=float, default=0.2)
    parser.add_argument("--gnn-epochs", type=int, default=35)
    parser.add_argument("--embedding-dim", type=int, default=24)
    parser.add_argument(
        "--hormone-prediction",
        action="store_true",
        help="evaluate LH/estrogen prediction from self-report-only inputs",
    )
    parser.add_argument(
        "--include-pdg-exploratory",
        action="store_true",
        help="also evaluate exploratory PdG prediction (requires --hormone-prediction)",
    )
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    args = parser.parse_args()
    if args.include_pdg_exploratory and not args.hormone_prediction:
        parser.error("--include-pdg-exploratory requires --hormone-prediction")
    if args.hormone_prediction:
        summary = run_hormone_prediction_cv(
            args.archive,
            folds=args.folds,
            seed=args.seed,
            gnn_epochs=args.gnn_epochs,
            include_pdg_exploratory=args.include_pdg_exploratory,
        )
    else:
        summary = run_cross_validation(
            args.archive,
            folds=args.folds,
            seed=args.seed,
            mask_rate=args.mask_rate,
            gnn_epochs=args.gnn_epochs,
            embedding_dim=args.embedding_dim,
        )
    if args.format == "json":
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        formatter = (
            hormone_prediction_to_markdown
            if args.hormone_prediction else to_markdown
        )
        print(formatter(summary))


if __name__ == "__main__":
    main()
