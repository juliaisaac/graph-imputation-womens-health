import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from mcphases_inventory import inventory_zip


class McphasesInventoryTests(unittest.TestCase):
    def test_inventory_distinguishes_absent_days_from_present_null_days(self):
        with tempfile.TemporaryDirectory() as directory:
            archive_path = Path(directory) / "fixture.zip"
            with ZipFile(archive_path, "w", ZIP_DEFLATED) as archive:
                archive.writestr(
                    "fixture/hormones_and_selfreport.csv",
                    "id,study_interval,is_weekend,day_in_study,lh,pdg,phase,headaches\n"
                    "participant-a,Interval 1,false,1,0,2.1,follicular,0\n"
                    "participant-a,Interval 1,false,2,,,follicular,\n"
                    "participant-a,Interval 1,false,4,3.2,,luteal,mild\n",
                )
                archive.writestr(
                    "fixture/steps.csv",
                    "id,study_interval,is_weekend,day_in_study,timestamp,steps\n"
                    "participant-a,Interval 1,false,1,08:00,0\n"
                    "participant-a,Interval 1,false,4,08:00,120\n",
                )

            report = inventory_zip(archive_path)

        hormones = report["tables"]["hormones_and_selfreport.csv"]
        coverage = hormones["day_coverage"]
        spans = coverage["observed_spans"]
        self.assertEqual(coverage["distinct_participant_interval_days"], 3)
        self.assertEqual(coverage["present_days_without_any_measurements"], 1)
        self.assertEqual(coverage["present_rows_with_all_measurements_null"], 1)
        self.assertEqual(spans["observed_day_slots"], 3)
        self.assertEqual(spans["span_day_slots"], 4)
        self.assertEqual(spans["missing_days_within_observed_spans"], 1)
        self.assertEqual(spans["groups_with_internal_missing_days"], 1)
        self.assertEqual(spans["missing_gap_runs_per_participant_interval"]["max"], 1)
        self.assertEqual(spans["observed_day_slots_without_measurements"], 1)
        self.assertEqual(spans["coverage_within_observed_spans"], 0.75)

        lh = next(column for column in hormones["columns"] if column["name"] == "lh")
        self.assertEqual(lh["null_count"], 1)
        self.assertEqual(lh["zero_count"], 1)
        headaches = next(
            column for column in hormones["columns"] if column["name"] == "headaches"
        )
        self.assertEqual(headaches["inferred_type"], "mixed")
        self.assertEqual(headaches["zero_count"], 1)
        self.assertNotIn("participant-a", json.dumps(report))
        self.assertEqual(
            report["daily_coverage"]["hormones_and_selfreport.csv"],
            spans,
        )
        step_spans = report["daily_coverage"]["key_wearable_tables"]["steps.csv"]
        self.assertEqual(
            step_spans["missing_days_within_observed_spans"],
            2,
        )

    def test_day_coverage_uses_each_participant_interval_separately(self):
        with tempfile.TemporaryDirectory() as directory:
            archive_path = Path(directory) / "fixture.zip"
            with ZipFile(archive_path, "w", ZIP_DEFLATED) as archive:
                archive.writestr(
                    "fixture/active_minutes.csv",
                    "id,study_interval,is_weekend,day_in_study,moderately\n"
                    "participant-a,Interval 1,false,1,10\n"
                    "participant-a,Interval 1,false,3,20\n"
                    "participant-a,Interval 2,false,1,30\n"
                    "participant-b,Interval 1,false,5,40\n",
                )

            report = inventory_zip(archive_path)

        spans = report["tables"]["active_minutes.csv"]["day_coverage"]["observed_spans"]
        self.assertEqual(spans["participant_interval_groups"], 3)
        self.assertEqual(spans["observed_day_slots"], 4)
        self.assertEqual(spans["span_day_slots"], 5)
        self.assertEqual(spans["missing_days_within_observed_spans"], 1)
        self.assertEqual(spans["coverage_within_observed_spans"], 0.8)


if __name__ == "__main__":
    unittest.main()
