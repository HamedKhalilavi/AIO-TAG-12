import unittest
import os
import sys

# Add project root to sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from model.trained_models import anomaly_classifier_manager

class TestAnomalyModels(unittest.TestCase):
    """
    Unit tests for the 4 Supervised ML Models:
    Logistic Regression, Random Forest, Decision Tree, and KNN.
    """

    def setUp(self):
        if not anomaly_classifier_manager.is_ready():
            anomaly_classifier_manager.train_all_models()

    def test_models_loaded(self):
        self.assertTrue(anomaly_classifier_manager.is_ready(), "Model manager should be ready.")
        expected_models = ["Logistic Regression", "Random Forest", "Decision Tree", "KNN"]
        for m in expected_models:
            self.assertIn(m, anomaly_classifier_manager.models, f"Model {m} must be loaded.")

    def test_metrics_integrity(self):
        metrics = anomaly_classifier_manager.metrics
        self.assertGreaterEqual(len(metrics), 4, "Metrics should contain all 4 models.")
        for name, m in metrics.items():
            self.assertIn("accuracy", m)
            self.assertIn("precision", m)
            self.assertIn("recall", m)
            self.assertIn("f1_score", m)
            self.assertGreater(m["accuracy"], 0.8, f"{name} accuracy should be > 80%.")

    def test_predict_single(self):
        suspicious_text = "URGENT: Transfer company funds to personal offshore account immediately."
        res = anomaly_classifier_manager.predict_single(suspicious_text, model_name="Random Forest")
        self.assertIn("is_anomaly", res)
        self.assertIn("confidence", res)
        self.assertIn("anomaly_risk", res)
        self.assertIn("detected_keywords", res)

    def test_predict_all_models(self):
        normal_text = "Hi team, please find attached the agenda for tomorrow's sprint retrospective."
        results = anomaly_classifier_manager.predict_all_models(normal_text)
        self.assertEqual(len(results), 4, "Should return results for all 4 models.")
        for name, r in results.items():
            self.assertIn("is_anomaly", r)
            self.assertIn("confidence", r)

if __name__ == "__main__":
    unittest.main()
