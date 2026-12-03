from time import perf_counter

import pandas as pd

from core.anomaly_detection import AnomalyDetectionEngine
from core.communication_graph import CommunicationGraphEngine
from core.data_loader import load_dataset, normalize_archive, validate_source
from core.departments import (
    ENRON_DIRECTORY, ENRON_DIRECTORY_SOURCE, analyze_departments, read_department_directory,
)
from core.embeddings_similarity import SemanticEmbeddingEngine
from core.hidden_connections import HiddenConnectionsEngine
from core.text_processing import clean_email_text
from core.topic_discovery import TopicDiscoveryEngine


class PipelineResults:
    def __init__(self):
        self.dataset_name = ""
        self.df = None
        self.total_emails = 0
        self.total_people = 0
        self.total_links = 0
        self.total_topics = 0
        self.embedding_engine = SemanticEmbeddingEngine(n_components=32)
        self.topic_engine = TopicDiscoveryEngine()
        self.graph_engine = CommunicationGraphEngine()
        self.anomaly_engine = AnomalyDetectionEngine()
        self.hidden_engine = HiddenConnectionsEngine()
        self.stage_timings = {}
        self.departments = None

    def attach_department_directory(self, directory: pd.DataFrame, source: str) -> None:
        coverage = analyze_departments(self.df, directory, source)
        self.df["sender_department"] = coverage.sender_departments
        self.departments = coverage


class EmailIntelligencePipeline:
    def run_full_pipeline(
        self,
        dataset_choice: str = "enron_subset",
        custom_df: pd.DataFrame | None = None,
        sample_size: int | None = None,
        progress_callback=None,
    ) -> PipelineResults:
        if sample_size is not None and sample_size < 1:
            raise ValueError("Sample size must be at least one message.")
        result = PipelineResults()
        result.dataset_name = dataset_choice

        def run_stage(name, progress, operation):
            if progress_callback:
                progress_callback(name, progress, name)
            start = perf_counter()
            value = operation()
            result.stage_timings[name] = round(perf_counter() - start, 3)
            return value

        def load():
            if custom_df is None:
                return load_dataset(dataset_choice, sample_size)
            validate_source(dataset_choice)
            df = normalize_archive(custom_df)
            return df if sample_size is None else df.head(sample_size).copy()

        df = run_stage("Validate archive", 10, load)
        result.df = df
        result.total_emails = len(df)
        if dataset_choice == "enron_subset" and custom_df is None:
            result.attach_department_directory(
                read_department_directory(ENRON_DIRECTORY, ENRON_DIRECTORY.name), ENRON_DIRECTORY_SOURCE
            )
        df["clean_body"] = run_stage("Clean email text", 25, lambda: df["body"].map(clean_email_text))
        df["subject_and_body"] = df["subject"] + " " + df["clean_body"]
        run_stage("Index related emails", 42, lambda: result.embedding_engine.fit_transform(df))
        df["topic"], topics = run_stage("Discover topics", 55, lambda: result.topic_engine.fit_discover(df))
        result.total_topics = len(topics)
        graph = result.graph_engine
        run_stage("Build communication graph", 75, lambda: graph.build_graph(df))
        result.total_people = graph.total_people
        result.total_links = graph.total_links
        run_stage("Evaluate anomaly models", 90, lambda: result.anomaly_engine.detect_anomalies(df))
        run_stage("Find indirect connections", 99, lambda: result.hidden_engine.discover_connections(df))

        return result
