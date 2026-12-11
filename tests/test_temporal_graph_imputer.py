import copy
import unittest

import numpy as np

from mcphases_imputation import SELF_REPORT_FIELDS, make_mask
from temporal_graph_experiments import (
    average_precision,
    paired_comparison,
    roc_auc,
    run_imputation_cv,
    run_surge_cv,
    surge_labels,
    synthetic_rows,
)
from temporal_graph_imputer import (
    CYCLE_BUCKETS,
    UNKNOWN_BUCKET,
    FeatureCodec,
    TemporalGraphImputer,
    cycle_buckets,
    group_structure,
    interpolate,
    temporal_edges,
)


def _rows(participants=8, seed=3):
    return synthetic_rows(participants, seed=seed, intervals=1, days_per_interval=40)["rows"]


class InterpolationTests(unittest.TestCase):
    def test_linear_and_one_sided_interpolation_use_visible_values_only(self):
        rows = [
            {"participant": "a", "interval": "1", "day": day, "values": {}}
            for day in (1, 2, 4, 5)
        ]
        groups, days, _ = group_structure(rows)
        values = np.asarray([[0.0], [9.0], [0.0], [4.0]])
        visible = np.asarray([[True], [False], [False], [True]])
        estimate, before, after = interpolate(
            values, visible, ["continuous"], groups, days, np.asarray([-1.0])
        )
        self.assertAlmostEqual(estimate[1, 0], 1.0)  # day 2 between day1=0 and day5=4
        self.assertAlmostEqual(estimate[2, 0], 3.0)
        self.assertEqual(before[1, 0], 1.0)
        self.assertEqual(after[1, 0], 3.0)
        self.assertEqual(before[0, 0], 0.0)  # visible cell keeps its own value
        visible[:] = False
        estimate, before, _ = interpolate(
            values, visible, ["continuous"], groups, days, np.asarray([-1.0])
        )
        np.testing.assert_allclose(estimate[:, 0], -1.0)  # fallback, never the hidden 9
        self.assertTrue((before == 30.0).all())

    def test_temporal_edges_stay_within_group_and_radius(self):
        rows = [
            {"participant": p, "interval": "1", "day": d, "values": {}}
            for p in ("a", "b") for d in (1, 2, 9, 20)
        ]
        groups, days, group_id = group_structure(rows)
        sources, targets, _ = temporal_edges(groups, days, radius=7)
        self.assertTrue(len(sources))
        self.assertTrue((group_id[sources] == group_id[targets]).all())
        self.assertTrue((np.abs(days[sources] - days[targets]) <= 7).all())

    def test_cycle_buckets_from_visible_flow(self):
        rows = [{"participant": "a", "interval": "1", "day": d, "values": {}} for d in range(1, 41)]
        groups, days, _ = group_structure(rows)
        values = np.zeros((40, 1))
        values[[4, 5, 32, 33], 0] = 4  # onsets on days 5 and 33
        visible = np.ones((40, 1), dtype=bool)
        since, until = cycle_buckets(values, visible, groups, days, 0)
        self.assertEqual(since[4], 0)
        self.assertEqual(since[10], 6)
        self.assertEqual(until[30], 1)  # day 31 -> onset day 33 is 2 days away
        self.assertEqual(since[0], UNKNOWN_BUCKET)
        visible[32, 0] = visible[33, 0] = False  # hiding flow removes the onset
        since, _ = cycle_buckets(values, visible, groups, days, 0)
        self.assertEqual(since[35], 31 if 31 < CYCLE_BUCKETS else UNKNOWN_BUCKET)


class ImputerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = _rows()
        participants = sorted({r["participant"] for r in rows})
        cls.fit_rows = [r for r in rows if r["participant"] not in participants[:2]]
        cls.test_rows = [r for r in rows if r["participant"] in participants[:2]]
        cls.model = TemporalGraphImputer(max_steps=20, hidden=16, seed=1).fit(cls.fit_rows)

    def test_untrained_model_reproduces_interpolation(self):
        model = TemporalGraphImputer(max_steps=0, hidden=16).fit(self.fit_rows)
        hidden = make_mask(self.test_rows, "random_day", 0.3, 5)
        predictions = model.predict(self.test_rows, hidden)
        graph = model._graph(model.reference_rows + self.test_rows,
                             np.arange(len(model.reference_rows) + len(self.test_rows))
                             < len(model.reference_rows))
        visible = graph["observed"].copy()
        offset = len(model.reference_rows)
        for row, feature in hidden:
            visible[offset + row, SELF_REPORT_FIELDS.index(feature)] = False
        estimate, _, _ = interpolate(graph["values"], visible, model.codec.kinds,
                                     graph["groups"], graph["days"], model.codec.fallback_vector())
        for row, feature in list(hidden)[:200]:
            j = SELF_REPORT_FIELDS.index(feature)
            expected = model.codec.decode(j, estimate[offset + row, j])
            if model.codec.kinds[j] == "continuous":
                self.assertAlmostEqual(predictions[row][feature], expected, places=3)
            elif model.codec.kinds[j] == "ordinal":
                fraction = estimate[offset + row, j] % 1.0
                if abs(fraction - 0.5) < 1e-3:
                    continue  # exact .5 ties are float32-sensitive in the logit head
                self.assertEqual(predictions[row][feature], expected)

    def test_hidden_values_cannot_change_predictions(self):
        hidden = make_mask(self.test_rows, "contiguous_day_block", 0.3, 2)
        baseline = self.model.predict(self.test_rows, hidden)
        perturbed = copy.deepcopy(self.test_rows)
        for row, feature in hidden:
            value = perturbed[row]["values"][feature]
            if isinstance(value, (int, float)):
                perturbed[row]["values"][feature] = value * 3 + 2 if isinstance(value, float) else 0
            else:
                perturbed[row]["values"][feature] = "Not at all"
        self.assertEqual(baseline, self.model.predict(perturbed, hidden))

    def test_held_out_participants_do_not_influence_each_other(self):
        participants = sorted({r["participant"] for r in self.test_rows})
        alone = [r for r in self.test_rows if r["participant"] == participants[0]]
        together = self.model.predict(self.test_rows)[:len(alone)]
        separate = self.model.predict(alone)
        for left, right in zip(together, separate):
            for feature in SELF_REPORT_FIELDS:
                if isinstance(left[feature], float):
                    self.assertAlmostEqual(left[feature], right[feature], places=4)
                else:
                    self.assertEqual(left[feature], right[feature])

    def test_auto_selects_lower_inner_validation_loss(self):
        model = TemporalGraphImputer(max_steps=20, hidden=16, seed=1, eval_every=5).fit(self.fit_rows)
        losses = model.candidate_losses
        self.assertEqual(set(losses), {"interpolation_prior", "no_interpolation_prior"})
        chosen = "interpolation_prior" if model.selected_interpolation else "no_interpolation_prior"
        self.assertEqual(losses[chosen], min(losses.values()))
        self.assertEqual(model.model.use_interpolation, model.selected_interpolation)
        fixed = TemporalGraphImputer(max_steps=5, hidden=16, use_interpolation=False).fit(self.fit_rows)
        self.assertEqual(list(fixed.candidate_losses), ["no_interpolation_prior"])
        self.assertFalse(fixed.selected_interpolation)

    def test_inner_validation_rows_do_not_fit_feature_codec(self):
        seed = 19
        model = TemporalGraphImputer(max_steps=0, hidden=8, seed=seed)
        model.codec = FeatureCodec(self.fit_rows, model.features)
        train_participants, _, _, _ = model._inner_split(self.fit_rows)
        expected = model.codec.stats["lh"]["mean"]
        validation = set({r["participant"] for r in self.fit_rows}) - set(train_participants)
        perturbed = copy.deepcopy(self.fit_rows)
        for row in perturbed:
            if row["participant"] in validation and row["values"]["lh"] is not None:
                row["values"]["lh"] += 1000.0
        other = TemporalGraphImputer(max_steps=0, hidden=8, seed=seed)
        other.codec = FeatureCodec(perturbed, other.features)
        other._inner_split(perturbed)
        self.assertAlmostEqual(other.codec.stats["lh"]["mean"], expected)

    def test_predictions_are_typed(self):
        prediction = self.model.predict(self.test_rows[:3])[0]
        self.assertIsInstance(prediction["lh"], float)
        self.assertGreaterEqual(prediction["lh"], 0.0)
        self.assertIn(prediction["cramps"], range(6))
        self.assertIn(prediction["flow_volume"], range(8))
        self.assertIn(prediction["flow_color"], self.model.codec.stats["flow_color"]["levels"])


class StatisticsTests(unittest.TestCase):
    def test_metrics(self):
        self.assertAlmostEqual(roc_auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]), 0.75)
        self.assertAlmostEqual(roc_auc([0, 1], [0.5, 0.5]), 0.5)
        self.assertAlmostEqual(average_precision([1, 0, 1], [0.9, 0.8, 0.1]), (1 + 2 / 3) / 2)
        result = paired_comparison([0.2, 0.3, 0.25, 0.1, 0.4, 0.3])
        self.assertGreater(result["ci_low"], 0)
        self.assertLess(result["p_value"], 0.1)

    def test_surge_labels_are_relative_to_group_median(self):
        rows = [
            {"participant": "a", "interval": "1", "day": d,
             "values": {"lh": 10.0 if d == 5 else (None if d == 6 else 2.0)}}
            for d in range(1, 9)
        ]
        labels = surge_labels(rows)
        self.assertEqual(labels[4], 1)
        self.assertEqual(labels[5], -1)
        self.assertEqual(labels[0], 0)


class EndToEndTests(unittest.TestCase):
    def test_pipelines_run(self):
        dataset = synthetic_rows(8, seed=0, intervals=1, days_per_interval=35)
        imputation = run_imputation_cv(dataset, folds=2, max_steps=4, hidden=8,
                                       include_branch_gnn=False,
                                       variants=("temporal_graph",))
        entry = imputation["patterns"]["random_day"]["cramps"]["methods"]["temporal_graph"]
        self.assertIsNotNone(entry["mean"])
        self.assertIn("improvement_vs_interpolation", entry)
        branch = run_imputation_cv(
            dataset, folds=2, max_steps=0, hidden=8, branch_epochs=1,
            variants=(),
        )
        self.assertEqual(branch["evaluation"]["branch_epochs"], 1)
        self.assertEqual(
            [fold["epochs"] for fold in branch["evaluation"]["branch_training"]],
            [1, 1],
        )
        self.assertTrue(all(
            np.isfinite(fold["last_masked_loss"])
            for fold in branch["evaluation"]["branch_training"]
        ))
        self.assertIsNotNone(
            branch["patterns"]["random_day"]["cramps"]["methods"]["branch_heterogeneous_gnn"]["mean"]
        )
        surge = run_surge_cv(dataset, folds=2, max_steps=4, hidden=8, lstm_seeds=1)
        self.assertIn("natural/temporal_graph", surge["results"])


if __name__ == "__main__":
    unittest.main()
