import unittest

import pandas as pd
from nltk.corpus import stopwords

from core.data_loader import ENRON_PATH, load_dataset, normalize_archive, read_archive
from core.departments import (
    ENRON_DIRECTORY, ENRON_DIRECTORY_SOURCE, analyze_departments, read_department_directory,
)
from core.text_processing import english_stop_words, tokenize_and_filter
from core.pipeline import EmailIntelligencePipeline


class TestEmailIntelligencePipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = EmailIntelligencePipeline().run_full_pipeline(sample_size=500)

    def test_enron_load_normalizes_observed_metadata(self):
        raw = read_archive(ENRON_PATH, ENRON_PATH.name)
        df = normalize_archive(raw, enron=True)
        self.assertEqual(df.attrs["ingestion"]["source_rows"], len(raw))
        self.assertEqual(len(df) + df.attrs["ingestion"]["invalid_rows"]
                         + df.attrs["ingestion"]["duplicate_rows"], len(raw))
        self.assertTrue(df["date"].is_monotonic_increasing)
        self.assertIn(", ", " ".join(df["to"].head(1000)))
        self.assertFalse(df["to"].str.contains("(?:^|, )'", regex=True).any())
        self.assertFalse({"sender_dept", "is_anomaly"}.intersection(df.columns))

    def test_missing_and_synthetic_sources_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown built-in archive"):
            load_dataset("unavailable")
        with self.assertRaisesRegex(ValueError, "known synthetic"):
            read_archive(None, "enterprise_phoenix_5842.parquet")
        raw = read_archive(ENRON_PATH, ENRON_PATH.name).head(2).copy()
        raw.loc[1, "message_id"] = "msg-intel-sim-0001"
        with self.assertRaisesRegex(ValueError, "known synthetic"):
            normalize_archive(raw)

    def test_archive_analytics_are_populated_with_real_records(self):
        result = self.result
        self.assertEqual(result.total_emails, 500)
        self.assertGreater(result.total_people, result.graph_engine.G.number_of_nodes())
        self.assertGreater(result.total_links, 0)
        self.assertGreater(result.total_topics, 0)
        self.assertEqual(result.topic_engine.get_topic_timeline(result.df).sum().sum(),
                         result.df["topic"].notna().sum())
        matches = result.embedding_engine.search_by_query("energy trading")
        self.assertTrue(matches)
        self.assertTrue(set(m["subject"] for m in matches).issubset(result.df["subject"]))
        self.assertEqual(result.embedding_engine.search_by_query("zyyxwvutsrq"), [])
        self.assertEqual(len(result.graph_engine.create_plotly_figure().data), 2)

    def test_archive_without_text_can_still_be_analyzed(self):
        raw = read_archive(ENRON_PATH, ENRON_PATH.name).head(3).copy()
        raw[["subject", "body"]] = ""
        result = EmailIntelligencePipeline().run_full_pipeline("headers only", custom_df=raw)
        self.assertEqual(result.total_topics, 0)
        self.assertEqual(result.embedding_engine.search_by_query("energy"), [])
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(result.df["date"]))


    def test_nltk_corpus_reaches_search_and_topic_analysis(self):
        stop_words = english_stop_words()
        self.assertIn("ourselves", stopwords.words("english"))
        self.assertEqual(self.result.embedding_engine.vectorizer.get_stop_words(), stop_words)
        self.assertEqual(tokenize_and_filter("ourselves energy"), ["energy"])
        self.assertEqual(self.result.embedding_engine.search_by_query("the and ourselves"), [])
        topic_words = " ".join(row["Terms"] for row in self.result.topic_engine.topic_summary)
        self.assertTrue(stop_words.isdisjoint(topic_words.replace(",", "").split()))

    def test_undated_timezone_is_never_filled_in(self):
        raw = read_archive(ENRON_PATH, ENRON_PATH.name).head(2).copy()
        raw.loc[0, "date"] = raw.at[0, "date"].split("+")[0]
        df = normalize_archive(raw)
        self.assertEqual(df.attrs["ingestion"]["invalid_rows"], 1)
        self.assertEqual(df["message_id"].tolist(), [raw.at[1, "message_id"]])


class TestDepartments(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = load_dataset()
        cls.directory = read_department_directory(ENRON_DIRECTORY, ENRON_DIRECTORY.name)
        cls.coverage = analyze_departments(cls.archive, cls.directory, ENRON_DIRECTORY_SOURCE)

    def test_public_evidence_has_partial_coverage_and_no_default_department(self):
        matched = self.coverage.sender_departments.dropna()
        self.assertEqual(len(matched), 3)
        self.assertTrue(self.archive.loc[matched.index, "from"].eq("christian.yoder@enron.com").all())
        self.assertEqual(int(self.coverage.recipient_counts["Recipient links"].sum()), 18)
        self.assertEqual(self.coverage.matched_links, 0)
        self.assertTrue(self.coverage.link_counts.empty)
        self.assertEqual(len(self.coverage.sender_departments), len(self.archive))

    def test_numeric_placeholders_and_overlaps_are_rejected(self):
        directory = self.directory.copy()
        directory.loc[0, "department"] = "1"
        with self.assertRaisesRegex(ValueError, "Numeric codes"):
            analyze_departments(self.archive, directory, ENRON_DIRECTORY_SOURCE)

        overlap = self.directory.head(1).copy()
        overlap.loc[0, "valid_from"] = "2001-01-01"
        directory = pd.concat([self.directory, overlap], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "dates overlap"):
            analyze_departments(self.archive, directory, ENRON_DIRECTORY_SOURCE)

    def test_unmatched_custom_archive_does_not_inherit_public_evidence(self):
        raw = read_archive(ENRON_PATH, ENRON_PATH.name).head(3).copy()
        raw["sender_department"] = 1
        result = EmailIntelligencePipeline().run_full_pipeline("Other verified export", custom_df=raw)
        self.assertIsNone(result.departments)
        self.assertNotIn("sender_department", result.df.columns)
