import unittest

from core.data_loader import load_dataset
from model.trained_models import (
    MODELS,
    REPLY_PREFIX,
    TARGET_ALERT_RATE,
    chronological_partitions,
    evaluate_archive,
)


class TestAnomalyModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_dataset()
        cls.evaluation = evaluate_archive(cls.df)

    def test_partitions_are_chronological_without_shared_subjects(self):
        rows, purged = chronological_partitions(self.df)
        partitions = [rows.loc[rows["partition"].eq(i)] for i in range(3)]
        self.assertGreater(purged, 0)
        keys = []
        for index, part in enumerate(partitions):
            if index:
                self.assertLess(partitions[index - 1]["date"].max(), part["date"].min())
            subject = part["subject"].str.replace(REPLY_PREFIX, "", regex=True)
            keys.append(set(subject.str.lower().str.replace(r"\s+", " ", regex=True).str.strip()) - {""})
        self.assertFalse(keys[0] & keys[1])
        self.assertFalse(keys[0] & keys[2])
        self.assertFalse(keys[1] & keys[2])

    def test_models_use_test_period_and_calibrate_alert_rate(self):
        result = self.evaluation
        self.assertEqual(tuple(result.metrics), MODELS)
        dates = result.partitions.set_index("Period")
        self.assertGreaterEqual(result.alerts["date"].min(), dates.at["Test", "First (UTC)"])
        for name, metrics in result.metrics.items():
            self.assertLessEqual(metrics["calibration_alert_rate"], TARGET_ALERT_RATE)
            self.assertEqual(metrics["test_messages"], dates.at["Test", "Messages"])
            self.assertEqual(metrics["test_alerts"], result.alerts["model"].eq(name).sum())
            self.assertAlmostEqual(metrics["test_alert_rate"], metrics["test_alerts"] / metrics["test_messages"])
            self.assertNotIn("accuracy", metrics)

    def test_short_archives_leave_model_evaluation_unavailable(self):
        result = evaluate_archive(self.df.head(30))
        self.assertFalse(result.metrics)
        self.assertTrue(result.alerts.empty)
        self.assertIn("each time partition", result.status)
