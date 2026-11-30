import unittest
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from model.trained_models import anomaly_classifier_manager

class TestAnomalyModels(unittest.TestCase):
    """
    Unit tests covering both supervised text classifiers and unsupervised
    behavioral anomaly detectors.
    """

    def setUp(self):
        if not anomaly_classifier_manager.is_ready():
            anomaly_classifier_manager.train_all_models()

    def test_text_models_loaded(self):
        self.assertTrue(anomaly_classifier_manager.is_ready(), "Model manager should be ready.")
        expected_models = ["Logistic Regression", "Random Forest", "Decision Tree", "KNN"]
        for m in expected_models:
            self.assertIn(m, anomaly_classifier_manager.text_models, f"Model {m} must be loaded.")

    def test_behavioral_models_loaded(self):
        expected_beh = ["Isolation Forest", "One-Class SVM", "Local Outlier Factor", "Autoencoder"]
        for m in expected_beh:
            self.assertIn(m, anomaly_classifier_manager.behavioral_models, f"Behavioral model {m} must be loaded.")

    def test_text_metrics_integrity(self):
        metrics = anomaly_classifier_manager.metrics
        self.assertGreaterEqual(len(metrics), 4, "Metrics should contain all 4 text models.")
        for name, m in metrics.items():
            self.assertIn("accuracy", m)
            self.assertIn("precision", m)
            self.assertIn("recall", m)
            self.assertIn("f1_score", m)
            self.assertGreater(m["accuracy"], 0.8, f"{name} accuracy should be > 80%.")

    def test_predict_single_text(self):
        suspicious_text = "URGENT: Transfer company funds to personal offshore account immediately."
        res = anomaly_classifier_manager.predict_single(suspicious_text, model_name="Random Forest")
        self.assertIn("is_anomaly", res)
        self.assertIn("confidence", res)
        self.assertIn("anomaly_risk", res)
        self.assertIn("detected_keywords", res)

    def test_predict_all_text_models(self):
        normal_text = "Hi team, please find attached the agenda for tomorrow's sprint retrospective."
        results = anomaly_classifier_manager.predict_all_models(normal_text)
        self.assertEqual(len(results), 4, "Should return results for all 4 text models.")
        for name, r in results.items():
            self.assertIn("is_anomaly", r)
            self.assertIn("confidence", r)

    def test_predict_behavioral_single(self):
        sample_features = {
            "hour": 23.0,
            "body_length": 5000.0,
            "subject_length": 120.0,
            "sender_email_count": 800.0,
            "sender_unique_recipients": 95.0,
            "sender_unique_topics": 8.0,
            "recipient_email_count": 10.0
        }
        res = anomaly_classifier_manager.predict_behavioral_single(sample_features)
        self.assertIn("model_votes", res)
        self.assertIn("anomalies_flagged", res)
        self.assertIn("consensus_anomaly", res)
        self.assertIsInstance(res["model_votes"], dict)

if __name__ == "__main__":
    unittest.main()
