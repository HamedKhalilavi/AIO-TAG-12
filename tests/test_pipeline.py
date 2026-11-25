import unittest
import os
import sys
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.data_loader import load_dataset
from core.text_processing import clean_email_text
from core.entity_extraction import extract_entities
from core.embeddings_similarity import SemanticEmbeddingEngine
from core.topic_discovery import TopicDiscoveryEngine
from core.communication_graph import CommunicationGraphEngine
from core.anomaly_detection import AnomalyDetectionEngine
from core.hidden_connections import HiddenConnectionsEngine
from core.pipeline import EmailIntelligencePipeline

class TestEmailIntelligencePipeline(unittest.TestCase):
    """
    Unit tests covering the complete 9-stage analysis pipeline defined in Challenge 8.
    """

    @classmethod
    def setUpClass(cls):
        cls.df = load_dataset("enterprise_phoenix", sample_size=300)

    def test_stage_1_and_2_data_loading(self):
        self.assertIsNotNone(self.df)
        self.assertGreater(len(self.df), 0)
        required_cols = ["from", "to", "subject", "body"]
        for c in required_cols:
            self.assertIn(c, self.df.columns)

    def test_stage_3_text_processing(self):
        sample_raw = "Hello team,\n> On Monday John wrote:\n> Ignore this.\nMeeting at 10 AM.\nhttp://example.com"
        cleaned = clean_email_text(sample_raw)
        self.assertNotIn("http://example.com", cleaned)
        self.assertIn("meeting", cleaned.lower())

    def test_stage_4_entity_extraction(self):
        sample_email = {
            "from": "alice.smith@company.com",
            "to": "bob.jones@external-partner.org",
            "subject": "Confidential Security Notice",
            "body": "Here are the secret credentials and private key for admin access."
        }
        entities = extract_entities(sample_email)
        self.assertTrue(entities["has_sensitive_content"])
        self.assertEqual(entities["sender_domain"], "company.com")
        self.assertIn("credentials", entities["sensitive_terms"])

    def test_stage_5_embeddings_similarity(self):
        engine = SemanticEmbeddingEngine()
        matrix = engine.fit_transform(self.df.head(50))
        self.assertIsNotNone(matrix)
        results = engine.search_by_query("Project Phoenix next steps", top_k=3)
        self.assertIsInstance(results, list)

    def test_stage_6_topic_discovery(self):
        engine = TopicDiscoveryEngine(n_topics=4)
        topics = engine.fit_discover(self.df.head(80))
        self.assertGreaterEqual(len(topics), 1)

    def test_stage_7_communication_graph(self):
        engine = CommunicationGraphEngine()
        G = engine.build_graph(self.df.head(100))
        self.assertGreater(G.number_of_nodes(), 0)
        self.assertGreater(G.number_of_edges(), 0)
        fig = engine.create_plotly_figure(G)
        self.assertIsNotNone(fig)

    def test_stage_8_anomaly_detection(self):
        engine = AnomalyDetectionEngine()
        anomalies = engine.detect_anomalies(self.df.head(100))
        self.assertIsInstance(anomalies, list)
        self.assertGreater(len(anomalies), 0)

    def test_stage_9_hidden_connections(self):
        engine = HiddenConnectionsEngine()
        insights = engine.discover_connections(self.df.head(100))
        self.assertIsInstance(insights, list)
        self.assertIsNotNone(engine.key_insight)

    def test_full_pipeline_orchestration(self):
        pipeline = EmailIntelligencePipeline()
        results = pipeline.run_full_pipeline("enterprise_phoenix", sample_size=100)
        self.assertEqual(results.total_emails, 100)
        self.assertGreater(results.total_people, 0)
        self.assertIsNotNone(results.df)

if __name__ == "__main__":
    unittest.main()
