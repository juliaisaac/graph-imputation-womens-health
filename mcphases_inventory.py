#!/usr/bin/env python3
"""Stream an mcPHASES ZIP and print aggregate-only table inventory metadata."""
import argparse
import csv
import io
import json
import math
import statistics
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile


NULL_TOKENS = {"", "na", "n/a", "nan", "null", "none"}
NON_MEASUREMENT_COLUMNS = {"id", "study_interval", "is_weekend", "phase"}
DAY_COLUMNS = (
    "day_in_study",
    "sleep_start_day_in_study",
    "start_day_in_study",
    "original_start_day_in_study",
)
BOOLEAN_TOKENS = {"true", "false", "yes", "no"}
KEY_WEARABLE_TABLES = (
    "active_minutes.csv",
    "steps.csv",
    "resting_heart_rate.csv",
    "heart_rate.csv",
    "sleep.csv",
    "wrist_temperature.csv",
)


def _is_null(value):
    return value.strip().casefold() in NULL_TOKENS


def _value_kind(value):
    folded = value.strip().casefold()
    if folded in BOOLEAN_TOKENS:
        return "boolean"
    try:
        number = float(value)
    except ValueError:
        return "string"
    if not math.isfinite(number):
        return "number"
    return "integer" if number.is_integer() else "number"


def _combined_kind(kinds):
    if not kinds:
        return "empty"
    if "string" in kinds:
        return "mixed" if len(kinds) > 1 else "string"
    if "number" in kinds and "integer" in kinds:
        return "number"
    if len(kinds) == 1:
        return next(iter(kinds))
    if kinds <= {"integer", "number"}:
        return "number"
    return "mixed"


def _study_day(value):
    if _is_null(value):
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    if not math.isfinite(number) or not number.is_integer():
        return None
    return int(number)


def _distribution(values):
    if not values:
        return {"min": None, "median": None, "p95": None, "max": None}
    ordered = sorted(values)
    p95_index = min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)
    return {
        "min": ordered[0],
        "median": statistics.median(ordered),
        "p95": ordered[p95_index],
        "max": ordered[-1],
    }


def _day_span_summary(participant_days, measured_day_keys):
    observed_days_per_group = []
    span_days_per_group = []
    missing_days_per_group = []
    max_gap_per_group = []
    gap_runs_per_group = []
    groups_with_gaps = 0
    observed_days_with_measurements = 0
    observed_days_without_measurements = 0
    total_observed_day_slots = 0
    total_span_day_slots = 0

    for (participant, interval), days in participant_days.items():
        ordered_days = sorted(days)
        if not ordered_days:
            continue
        span = ordered_days[-1] - ordered_days[0] + 1
        gaps = []
        for previous, current in zip(ordered_days, ordered_days[1:]):
            if current - previous > 1:
                gaps.append(current - previous - 1)
        missing = sum(gaps)
        observed_days_per_group.append(len(ordered_days))
        span_days_per_group.append(span)
        missing_days_per_group.append(missing)
        max_gap_per_group.append(max(gaps, default=0))
        gap_runs_per_group.append(len(gaps))
        groups_with_gaps += missing > 0
        total_observed_day_slots += len(ordered_days)
        total_span_day_slots += span
        for day in ordered_days:
            if (participant, interval, day) in measured_day_keys:
                observed_days_with_measurements += 1
            else:
                observed_days_without_measurements += 1

    total_missing = total_span_day_slots - total_observed_day_slots
    return {
        "participant_interval_groups": len(observed_days_per_group),
        "observed_days_per_participant_interval": _distribution(observed_days_per_group),
        "observed_span_days_per_participant_interval": _distribution(span_days_per_group),
        "missing_days_within_observed_span_per_participant_interval": _distribution(
            missing_days_per_group
        ),
        "longest_missing_gap_days_per_participant_interval": _distribution(max_gap_per_group),
        "missing_gap_runs_per_participant_interval": _distribution(gap_runs_per_group),
        "groups_with_internal_missing_days": groups_with_gaps,
        "groups_with_internal_missing_days_rate": (
            groups_with_gaps / len(observed_days_per_group)
            if observed_days_per_group else None
        ),
        "observed_day_slots_with_measurements": observed_days_with_measurements,
        "observed_day_slots_without_measurements": observed_days_without_measurements,
        "observed_day_slots": total_observed_day_slots,
        "span_day_slots": total_span_day_slots,
        "missing_days_within_observed_spans": total_missing,
        "coverage_within_observed_spans": (
            total_observed_day_slots / total_span_day_slots
            if total_span_day_slots else None
        ),
    }


def inventory_zip(path):
    """Return schemas and aggregate coverage without exposing row-level values."""
    path = Path(path)
    tables = {}
    day_keys = {}

    with ZipFile(path) as archive:
        csv_files = sorted(
            (entry for entry in archive.infolist() if entry.filename.lower().endswith(".csv")),
            key=lambda entry: entry.filename.casefold(),
        )
        for entry in csv_files:
            table_name = Path(entry.filename).name
            with archive.open(entry) as binary:
                text = io.TextIOWrapper(binary, encoding="utf-8-sig", newline="")
                reader = csv.DictReader(text)
                columns = reader.fieldnames or []
                column_kinds = {column: set() for column in columns}
                null_counts = Counter()
                zero_counts = Counter()
                participants = set()
                participants_by_interval = defaultdict(set)
                interval_rows = Counter()
                day_column = next((name for name in DAY_COLUMNS if name in columns), None)
                daily_key_counts = Counter()
                day_values = set()
                participant_days = defaultdict(set)
                measured_day_keys = set()
                measurement_columns = [
                    column for column in columns
                    if column not in NON_MEASUREMENT_COLUMNS
                    and column not in DAY_COLUMNS
                    and not column.endswith("_timestamp")
                    and column != "timestamp"
                ]
                present_rows_with_all_measurements_null = 0
                rows = 0
                rows_without_day_key = 0

                for row in reader:
                    rows += 1
                    for column in columns:
                        value = row.get(column, "")
                        if _is_null(value):
                            null_counts[column] += 1
                            continue
                        kind = _value_kind(value)
                        column_kinds[column].add(kind)
                        if kind in {"integer", "number"}:
                            try:
                                if float(value) == 0:
                                    zero_counts[column] += 1
                            except ValueError:
                                pass

                    participant = row.get("id", "")
                    interval = row.get("study_interval", "")
                    if "id" in columns and not _is_null(participant):
                        participants.add(participant)
                        if "study_interval" in columns and not _is_null(interval):
                            participants_by_interval[interval].add(participant)
                    if "study_interval" in columns and not _is_null(interval):
                        interval_rows[interval] += 1

                    if day_column is not None and "id" in columns and "study_interval" in columns:
                        day = _study_day(row.get(day_column, ""))
                        if day is None or _is_null(participant) or _is_null(interval):
                            rows_without_day_key += 1
                            continue
                        key = (participant, interval, day)
                        daily_key_counts[key] += 1
                        day_values.add(day)
                        group = (participant, interval)
                        participant_days[group].add(day)
                        if any(
                            not _is_null(row.get(column, ""))
                            for column in measurement_columns
                        ):
                            measured_day_keys.add(key)
                        elif measurement_columns:
                            present_rows_with_all_measurements_null += 1
                    elif day_column is not None:
                        if _study_day(row.get(day_column, "")) is None:
                            rows_without_day_key += 1

                day_key_set = set(daily_key_counts)
                day_coverage = (
                    {
                        "min": min(day_values) if day_values else None,
                        "max": max(day_values) if day_values else None,
                        "distinct_days": len(day_values),
                        "rows_without_valid_day_key": rows_without_day_key,
                        "distinct_participant_interval_days": len(daily_key_counts),
                        "multirow_day_keys": sum(count > 1 for count in daily_key_counts.values()),
                        "rows_on_multirow_day_keys": sum(
                            count for count in daily_key_counts.values() if count > 1
                        ),
                        "records_per_participant_interval_day": _distribution(
                            list(daily_key_counts.values())
                        ),
                        "present_rows_with_all_measurements_null": (
                            present_rows_with_all_measurements_null
                        ),
                        "present_days_without_any_measurements": len(
                            day_key_set - measured_day_keys
                        ),
                        "present_days_with_any_measurements": len(measured_day_keys),
                        "observed_spans": _day_span_summary(
                            participant_days,
                            measured_day_keys,
                        ),
                    }
                    if day_column is not None
                    else None
                )
                table = {
                    "columns": [
                        {
                            "name": column,
                            "inferred_type": _combined_kind(column_kinds[column]),
                            "null_count": null_counts[column],
                            "null_rate": (null_counts[column] / rows) if rows else None,
                            "zero_count": zero_counts[column]
                            if _combined_kind(column_kinds[column])
                            not in {"empty", "string", "boolean"}
                            else None,
                        }
                        for column in columns
                    ],
                    "row_count": rows,
                    "participant_count": len(participants),
                    "study_intervals": {
                        interval: {
                            "row_count": count,
                            "participant_count": len(participants_by_interval[interval]),
                        }
                        for interval, count in sorted(interval_rows.items())
                    },
                    "day_column": day_column,
                    "day_coverage": day_coverage,
                }
                tables[table_name] = table
                if day_column is not None and daily_key_counts:
                    day_keys[table_name] = day_key_set

    shared_counts = Counter()
    key_tables = defaultdict(list)
    for table_name, keys in day_keys.items():
        for key in keys:
            key_tables[key].append(table_name)
    for matching_tables in key_tables.values():
        for left, right in combinations(sorted(matching_tables), 2):
            shared_counts[(left, right)] += 1

    overlaps = []
    for (left, right), intersection in sorted(shared_counts.items()):
        union = len(day_keys[left]) + len(day_keys[right]) - intersection
        overlaps.append({
            "table_a": left,
            "table_b": right,
            "shared_participant_interval_days": intersection,
            "jaccard": intersection / union if union else None,
        })

    daily_coverage = {}
    if "hormones_and_selfreport.csv" in tables:
        daily_coverage["hormones_and_selfreport.csv"] = tables[
            "hormones_and_selfreport.csv"
        ]["day_coverage"]["observed_spans"]
    daily_coverage["key_wearable_tables"] = {
        table_name: tables[table_name]["day_coverage"]["observed_spans"]
        for table_name in KEY_WEARABLE_TABLES
        if table_name in tables and tables[table_name]["day_coverage"] is not None
    }

    return {
        "archive": path.name,
        "table_count": len(tables),
        "tables": tables,
        "daily_coverage": daily_coverage,
        "cross_table_overlap": overlaps,
        "privacy_note": "No row samples or participant identifiers are included.",
    }


def main():
    parser = argparse.ArgumentParser(
        description="Stream a mcPHASES ZIP and print only aggregate inventory metadata."
    )
    parser.add_argument("archive", type=Path, help="Path to the local mcPHASES ZIP")
    args = parser.parse_args()
    print(json.dumps(inventory_zip(args.archive), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
