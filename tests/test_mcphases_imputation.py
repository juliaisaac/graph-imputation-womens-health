import csv
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from mcphases_imputation import (
    BASELINES,
    CONTINUOUS_FEATURES,
    HeterogeneousGraphImputer,
    MASK_PATTERNS,
    SELF_REPORT_INPUT_FIELDS,
    SELF_REPORT_FIELDS,
    _build_profiles,
    _aggregate_participant_metrics,
    _fill_self_reports,
    _fit_self_report_fills,
    _feature_type,
    _fit_feature_statistics,
    _folds,
    hormone_prediction_to_markdown,
    _make_self_report_design,
    _participant_neighbors,
    _profile_similarity,
    _ridge_predict,
    _select_gnn_architecture,
    _self_report_only_rows,
    _temporal_neighbors,
    load_daily_data,
    make_mask,
    run_cross_validation,
    run_hormone_prediction_cv,
)


def _fixture_archive(path, participant_count=8, days=8, intervals=("Interval 1",)):
    fields = [
        "id", "study_interval", "is_weekend", "day_in_study", *SELF_REPORT_FIELDS
    ]
    with ZipFile(path, "w", ZIP_DEFLATED) as archive:
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "hormones_and_selfreport.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                for participant_index in range(participant_count):
                    for interval_index, interval in enumerate(intervals):
                        for day in range(1, days + 1):
                            row = {
                                "id": f"participant-{participant_index}",
                                "study_interval": interval,
                                "is_weekend": "false",
                                "day_in_study": day,
                                "lh": "0" if day == 1 else str(participant_index + day),
                                "estrogen": str(2 * participant_index + day),
                                "pdg": str(participant_index + 0.1 * day),
                                "flow_volume": (
                                    "Not at all" if day % 2 else "Moderate"
                                ),
                                "flow_color": "Not at all" if day % 2 else "Bright Red",
                                "appetite": "Moderate" if day % 2 else "Low",
                                "exerciselevel": "Low" if day % 2 else "High",
                                "headaches": "Not at all" if day % 2 else "Moderate",
                                "cramps": "Low" if day % 2 else "High",
                                "sorebreasts": "Not at all" if day % 2 else "Low",
                                "fatigue": "Moderate" if day % 2 else "High",
                                "sleepissue": "Low" if day % 2 else "Moderate",
                                "moodswing": "Not at all" if day % 2 else "High",
                                "stress": "Low" if day % 2 else "Moderate",
                                "foodcravings": "Not at all" if day % 2 else "Low",
                                "indigestion": "Low" if day % 2 else "Moderate",
                                "bloating": "Not at all" if day % 2 else "High",
                            }
                            if day == 2:
                                row["pdg"] = ""
                            writer.writerow(row)
            archive.write(
                csv_path,
                "fixture/hormones_and_selfreport.csv",
            )


class McphasesImputationTests(unittest.TestCase):
    def test_loader_preserves_zero_and_null_as_distinct_states(self):
        with tempfile.TemporaryDirectory() as directory:
            archive_path = Path(directory) / "fixture.zip"
            _fixture_archive(archive_path, participant_count=4, days=4)
            data = load_daily_data(archive_path)

        row = next(
            row for row in data["rows"]
            if row["participant"] == "participant-0" and row["day"] == 1
        )
        pdg_missing = next(
            row for row in data["rows"]
            if row["participant"] == "participant-0" and row["day"] == 2
        )
        self.assertEqual(row["values"]["lh"], 0.0)
        self.assertIsNone(pdg_missing["values"]["pdg"])
        self.assertEqual(data["participant_count"], 4)

    def test_masking_only_selects_observed_targets_and_block_days_are_contiguous(self):
        rows = [
            {
                "participant": "p",
                "interval": "Interval 1",
                "day": day,
                "values": {
                    feature: (None if feature == "pdg" and day == 2 else day)
                    for feature in SELF_REPORT_FIELDS
                },
            }
            for day in range(1, 11)
        ]
        random_hidden = make_mask(rows, "random_cell", 0.4, seed=7)
        block_hidden = make_mask(rows, "contiguous_day_block", 0.3, seed=8)
        self.assertTrue(all(rows[index]["values"][field] is not None
                            for index, field in random_hidden | block_hidden))
        hidden_days = sorted({rows[index]["day"] for index, _ in block_hidden})
        self.assertEqual(hidden_days, list(range(hidden_days[0], hidden_days[-1] + 1)))
        self.assertEqual(len(hidden_days), 3)

    def test_participant_folds_are_disjoint_and_complete(self):
        participants = [f"participant-{index}" for index in range(11)]
        folds = _folds(participants, fold_count=4, seed=19)
        self.assertEqual(set.union(*folds), set(participants))
        for index, fold in enumerate(folds):
            self.assertFalse(any(fold & other for other in folds[index + 1:]))

    def test_participant_peer_links_use_visible_profiles_and_fit_only_references(self):
        rows = [
            {
                "participant": participant,
                "interval": "Interval 1",
                "day": day,
                "values": {
                    feature: (
                        float(day + participant_index)
                        if _feature_type(feature) == "continuous"
                        else 3.0 if _feature_type(feature) == "ordinal"
                        else "same" if participant_index % 2 == 0 else "different"
                    )
                    for feature in SELF_REPORT_FIELDS
                },
            }
            for participant_index, participant in enumerate(
                ("fit-a", "fit-b", "test-a", "test-b")
            )
            for day in (1, 2)
        ]
        visible = np.ones((len(rows), len(SELF_REPORT_FIELDS)), dtype=bool)
        target_index = next(
            index for index, row in enumerate(rows)
            if row["participant"] == "test-a" and row["day"] == 1
        )
        feature_index = SELF_REPORT_FIELDS.index("lh")
        visible[target_index, feature_index] = False
        fit_indices = [
            index for index, row in enumerate(rows)
            if row["participant"] in {"fit-a", "fit-b"}
        ]
        stats = _fit_feature_statistics(rows, fit_indices)
        before = _participant_neighbors(
            rows, visible, stats, fit_participants={"fit-a", "fit-b"}
        )
        rows[target_index]["values"]["lh"] = 1_000_000.0
        after = _participant_neighbors(
            rows, visible, stats, fit_participants={"fit-a", "fit-b"}
        )

        self.assertEqual(before, after)
        for participant in ("test-a", "test-b"):
            self.assertTrue(after[participant])
            self.assertTrue(all(
                neighbor in {"fit-a", "fit-b"}
                for neighbor, _ in after[participant]
            ))
        self.assertTrue(all(
            neighbor in {"fit-a", "fit-b"}
            for participant in ("fit-a", "fit-b")
            for neighbor, _ in after[participant]
        ))

    def test_temporal_edges_never_bridge_calendar_gaps_or_groups(self):
        rows = [
            {"participant": "p1", "interval": "a", "day": day}
            for day in (1, 2, 4)
        ] + [
            {"participant": "p1", "interval": "b", "day": 3},
            {"participant": "p2", "interval": "a", "day": 3},
        ]
        neighbors = _temporal_neighbors(rows)
        self.assertEqual(neighbors[0], [1])
        self.assertEqual(neighbors[1], [0])
        self.assertEqual(neighbors[2], [])
        self.assertEqual(neighbors[3], [])
        self.assertEqual(neighbors[4], [])

    def test_split_assignment_is_independent_of_masked_values(self):
        with tempfile.TemporaryDirectory() as directory:
            archive_path = Path(directory) / "fixture.zip"
            _fixture_archive(archive_path, participant_count=8, days=4)
            rows = load_daily_data(archive_path)["rows"]
        participants_before = {row["participant"] for row in rows}
        splits_before = _folds(participants_before, fold_count=4, seed=19)
        row = rows[0]
        row["values"]["lh"] = 1_000_000.0
        participants_after = {row["participant"] for row in rows}
        splits_after = _folds(participants_after, fold_count=4, seed=19)
        self.assertEqual(splits_before, splits_after)

    def test_test_targets_do_not_change_fit_normalization_or_query_profile(self):
        rows = [
            {
                "participant": f"participant-{index}",
                "interval": "Interval 1",
                "day": 1,
                "values": {
                    feature: (
                        float(index + 1)
                        if _feature_type(feature) == "continuous"
                        else 3.0 if _feature_type(feature) == "ordinal"
                        else "same"
                    )
                    for feature in SELF_REPORT_FIELDS
                },
            }
            for index in range(4)
        ]
        hidden = {(3, "lh")}
        fit_indices = [0, 1, 2]
        before_stats = _fit_feature_statistics(rows, fit_indices)
        before_profile = _build_profiles(rows, [3], hidden, True)
        rows[3]["values"]["lh"] = 1_000_000.0
        after_stats = _fit_feature_statistics(rows, fit_indices)
        after_profile = _build_profiles(rows, [3], hidden, True)
        self.assertEqual(before_stats, after_stats)
        self.assertEqual(before_profile, after_profile)
        self.assertIsNone(after_profile[("participant-3", "Interval 1")]["lh"])

    def test_artificial_training_targets_do_not_change_epoch_normalization(self):
        rows = [
            {
                "participant": f"participant-{index}",
                "interval": "Interval 1",
                "day": 1,
                "values": {
                    feature: (
                        float(index + 1)
                        if _feature_type(feature) == "continuous"
                        else 3.0 if _feature_type(feature) == "ordinal"
                        else "same"
                    )
                    for feature in SELF_REPORT_FIELDS
                },
            }
            for index in range(4)
        ]
        visible = np.ones((len(rows), len(SELF_REPORT_FIELDS)), dtype=bool)
        visible[3, SELF_REPORT_FIELDS.index("lh")] = False
        before = _fit_feature_statistics(
            rows, range(len(rows)), visible_mask=visible
        )
        rows[3]["values"]["lh"] = 1_000_000.0
        after = _fit_feature_statistics(
            rows, range(len(rows)), visible_mask=visible
        )
        self.assertEqual(before, after)

    def test_graph_similarity_excludes_the_target_feature(self):
        stats = _fit_feature_statistics([
            {
                "values": {
                    feature: (
                        1.0 if _feature_type(feature) == "continuous"
                        else 3.0 if _feature_type(feature) == "ordinal"
                        else "same"
                    )
                    for feature in SELF_REPORT_FIELDS
                }
            },
            {
                "values": {
                    feature: (
                        2.0 if _feature_type(feature) == "continuous"
                        else 4.0 if _feature_type(feature) == "ordinal"
                        else "different"
                    )
                    for feature in SELF_REPORT_FIELDS
                }
            },
        ], [0, 1])
        left = {
            feature: (
                1.0 if _feature_type(feature) == "continuous"
                else 3.0 if _feature_type(feature) == "ordinal"
                else "same"
            )
            for feature in SELF_REPORT_FIELDS
        }
        right = {
            feature: (
                2.0 if _feature_type(feature) == "continuous"
                else 4.0 if _feature_type(feature) == "ordinal"
                else "same"
            )
            for feature in SELF_REPORT_FIELDS
        }
        left["lh"] = 0.0
        right["lh"] = 1_000_000.0
        self.assertEqual(
            _profile_similarity(left, right, "lh", stats),
            _profile_similarity({**left, "lh": 50_000.0}, right, "lh", stats),
        )

    def test_gnn_predictions_do_not_use_a_hidden_target_value(self):
        with tempfile.TemporaryDirectory() as directory:
            archive_path = Path(directory) / "fixture.zip"
            _fixture_archive(archive_path, participant_count=4, days=4)
            rows = load_daily_data(archive_path)["rows"]
        fit_rows = [row for row in rows if row["participant"] != "participant-3"]
        query = next(
            row.copy() for row in rows
            if row["participant"] == "participant-3" and row["day"] == 2
        )
        query["values"] = dict(query["values"])
        model = HeterogeneousGraphImputer(fit_rows, embedding_dim=8, seed=5)
        initial_temporal_weights = model.temporal_weights.copy()
        initial_peer_weights = model.peer_weights.copy()
        model.fit(epochs=3)
        self.assertFalse(np.array_equal(
            initial_temporal_weights, model.temporal_weights
        ))
        self.assertFalse(np.array_equal(initial_peer_weights, model.peer_weights))
        hidden = {(0, "lh")}
        before = model.predict([query], hidden=hidden)[0]
        query["values"]["lh"] = 1_000_000.0
        after = model.predict([query], hidden=hidden)[0]
        self.assertEqual(before, after)

    def test_category_vocabulary_comes_only_from_fit_participants(self):
        with tempfile.TemporaryDirectory() as directory:
            archive_path = Path(directory) / "fixture.zip"
            _fixture_archive(archive_path, participant_count=4, days=4)
            rows = load_daily_data(archive_path)["rows"]
        fit_rows = [row for row in rows if row["participant"] != "participant-3"]
        model = HeterogeneousGraphImputer(
            fit_rows, embedding_dim=8, seed=6
        ).fit(epochs=2)
        query = next(
            dict(row) for row in rows
            if row["participant"] == "participant-3" and row["day"] == 2
        )
        query["values"] = dict(query["values"])
        query["values"]["flow_color"] = "fit-exclusive-test-level"
        self.assertNotIn(
            "fit-exclusive-test-level",
            model.category_levels["flow_color"],
        )
        prediction = model.predict(
            [query], hidden={(0, "flow_color")}
        )[0]["flow_color"]
        self.assertIn(prediction, model.category_levels["flow_color"])

    def test_self_report_only_gnn_predictions_ignore_all_hormone_label_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            archive_path = Path(directory) / "fixture.zip"
            _fixture_archive(archive_path, participant_count=4, days=4)
            source_rows = load_daily_data(archive_path)["rows"]
        input_rows = _self_report_only_rows(source_rows)
        self.assertEqual(
            set(input_rows[0]["values"]), set(SELF_REPORT_INPUT_FIELDS)
        )
        self.assertNotIn("lh", input_rows[0]["values"])
        self.assertNotIn("estrogen", input_rows[0]["values"])
        self.assertNotIn("pdg", input_rows[0]["values"])
        fit_rows = [row for row in input_rows if row["participant"] != "participant-3"]
        query_index = next(
            index for index, row in enumerate(input_rows)
            if row["participant"] == "participant-3" and row["day"] == 2
        )
        query = input_rows[query_index]
        model = HeterogeneousGraphImputer(
            fit_rows,
            embedding_dim=8,
            seed=13,
            features=SELF_REPORT_INPUT_FIELDS,
        ).fit(epochs=2)
        before = model.predict([query])[0]
        for row in source_rows:
            if row["participant"] == "participant-3":
                row["values"]["lh"] = 1_000_000.0
                row["values"]["estrogen"] = 2_000_000.0
                row["values"]["pdg"] = 3_000_000.0
        after = model.predict([_self_report_only_rows(source_rows)[query_index]])[0]
        self.assertEqual(before, after)

    def test_hormone_prediction_conditions_use_matched_held_out_targets(self):
        with tempfile.TemporaryDirectory() as directory:
            archive_path = Path(directory) / "fixture.zip"
            _fixture_archive(
                archive_path, participant_count=8, days=6,
                intervals=("Interval 1", "Interval 2"),
            )
            result = run_hormone_prediction_cv(
                archive_path,
                folds=4,
                seed=7,
                gnn_epochs=2,
                inner_folds=2,
                include_pdg_exploratory=True,
                architecture_configs=[{
                    "name": "fixture",
                    "embedding_dim": 8,
                    "use_participant_edges": True,
                    "use_temporal_edges": True,
                }],
            )

        self.assertEqual(
            result["evaluation"]["excluded_predictor_columns"],
            ["lh", "estrogen", "pdg", "phase"],
        )
        self.assertIn(
            "never encoded as a model feature",
            result["evaluation"]["participant_identifier_policy"],
        )
        self.assertTrue(
            result["evaluation"]["same_observed_held_out_targets_for_all_conditions"]
        )
        self.assertEqual(
            result["evaluation"]["architecture_selection_targets"], ["lh", "estrogen"]
        )
        self.assertEqual(result["evaluation"]["exploratory_targets"], ["pdg"])
        self.assertEqual(
            result["evaluation"]["selected_architecture_counts"], {"fixture": 4}
        )
        for target in ("lh", "estrogen", "pdg"):
            conditions = result["targets"][target]
            self.assertEqual(
                set(conditions), {"train_median_mode", "tuned_gnn_imputed"}
            )
            self.assertEqual(
                conditions["train_median_mode"]["targets"],
                conditions["tuned_gnn_imputed"]["targets"],
            )
            self.assertEqual(
                conditions["train_median_mode"]["participants"],
                conditions["tuned_gnn_imputed"]["participants"],
            )
            expected_targets = 8 * 6 * 2 if target != "pdg" else 8 * 5 * 2
            self.assertEqual(conditions["train_median_mode"]["targets"], expected_targets)
            self.assertEqual(
                set(conditions["tuned_gnn_imputed"]["metrics"]), {"mae", "rmse"}
            )
        self.assertEqual(
            result["evaluation"]["target_support"]["pdg"]
            ["participants_with_observations"],
            8,
        )
        report = hormone_prediction_to_markdown(result)
        self.assertIn("| `pdg` |", report)
        self.assertIn("does not influence architecture selection", report)

    def test_outer_held_out_hormones_do_not_affect_architecture_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            archive_path = Path(directory) / "fixture.zip"
            _fixture_archive(archive_path, participant_count=8, days=4)
            source_rows = load_daily_data(archive_path)["rows"]
        input_rows = _self_report_only_rows(source_rows)
        held_out_participants = {"participant-6", "participant-7"}
        fit_indices = [
            index for index, row in enumerate(source_rows)
            if row["participant"] not in held_out_participants
        ]
        configs = [
            {
                "name": "full",
                "embedding_dim": 4,
                "use_participant_edges": True,
                "use_temporal_edges": True,
            },
            {
                "name": "feature_only",
                "embedding_dim": 4,
                "use_participant_edges": False,
                "use_temporal_edges": False,
            },
        ]
        selected_before, scores_before = _select_gnn_architecture(
            source_rows, input_rows, fit_indices, 31, 2, 1, 10.0, configs
        )
        for row in source_rows:
            if row["participant"] in held_out_participants:
                row["values"]["lh"] = 1_000_000.0
                row["values"]["estrogen"] = 2_000_000.0
                row["values"]["pdg"] = 3_000_000.0
        selected_after, scores_after = _select_gnn_architecture(
            source_rows, _self_report_only_rows(source_rows), fit_indices,
            31, 2, 1, 10.0, configs,
        )
        self.assertEqual(selected_before, selected_after)
        self.assertEqual(scores_before, scores_after)

    def test_held_out_hormone_labels_cannot_change_supervised_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            archive_path = Path(directory) / "fixture.zip"
            _fixture_archive(archive_path, participant_count=4, days=4)
            source_rows = load_daily_data(archive_path)["rows"]
        input_rows = _self_report_only_rows(source_rows)
        fit_indices = [
            index for index, row in enumerate(source_rows)
            if row["participant"] != "participant-3"
        ]
        test_indices = [
            index for index, row in enumerate(source_rows)
            if row["participant"] == "participant-3"
        ]
        fit_rows = [input_rows[index] for index in fit_indices]
        test_rows = [input_rows[index] for index in test_indices]
        fills, categories = _fit_self_report_fills(fit_rows)
        train_design = _make_self_report_design(
            fit_rows, _fill_self_reports(fit_rows, fills), categories
        )
        test_design = _make_self_report_design(
            test_rows, _fill_self_reports(test_rows, fills), categories
        )
        train_y = np.asarray([
            source_rows[index]["values"]["lh"] for index in fit_indices
        ], dtype=float)
        before = _ridge_predict(train_design, train_y, test_design)

        for index in test_indices:
            source_rows[index]["values"]["lh"] = 1_000_000.0
            source_rows[index]["values"]["estrogen"] = 2_000_000.0
        updated_inputs = _self_report_only_rows(source_rows)
        updated_test_rows = [updated_inputs[index] for index in test_indices]
        updated_test_design = _make_self_report_design(
            updated_test_rows, _fill_self_reports(updated_test_rows, fills), categories
        )
        after = _ridge_predict(train_design, train_y, updated_test_design)
        np.testing.assert_array_equal(before, after)

    def test_metrics_weight_participants_equally(self):
        records = [
            ("participant-a", 0.0, 1.0),
            ("participant-a", 10.0, 11.0),
            ("participant-b", 100.0, 110.0),
        ]
        result = _aggregate_participant_metrics(records, "lh")
        self.assertEqual(result["participants"], 2)
        self.assertEqual(result["targets"], 3)
        self.assertEqual(result["metrics"]["mae"]["mean"], 5.5)

    def test_cross_validation_emits_only_aggregate_results_and_compares_baselines(self):
        with tempfile.TemporaryDirectory() as directory:
            archive_path = Path(directory) / "fixture.zip"
            _fixture_archive(
                archive_path,
                participant_count=8,
                days=8,
                intervals=("Interval 1", "Interval 2"),
            )
            result = run_cross_validation(
                archive_path, folds=4, seed=3, mask_rate=0.25
            )

        self.assertEqual(result["evaluation"]["participant_count"], 8)
        self.assertEqual(result["evaluation"]["prediction_labels"], "none")
        self.assertNotIn("phase", SELF_REPORT_FIELDS)
        self.assertEqual(set(result["patterns"]), set(MASK_PATTERNS))
        for pattern in MASK_PATTERNS:
            self.assertEqual(
                set(result["patterns"][pattern]["baselines"]),
                set(BASELINES),
            )
            for baseline in BASELINES:
                for feature in SELF_REPORT_FIELDS:
                    metric = result["patterns"][pattern]["baselines"][baseline][feature]
                    self.assertGreater(metric["targets"], 0)
                    self.assertLessEqual(metric["participants"], 8)
        serialized = json.dumps(result)
        self.assertNotIn("participant-0", serialized)
        self.assertNotIn("Interval 1", serialized)


if __name__ == "__main__":
    unittest.main()
