import time
import pandas as pd
from typing import Dict, Any, List, Optional, Callable

from core.data_loader import load_dataset
from core.text_processing import clean_email_text
from core.entity_extraction import extract_entities
from core.embeddings_similarity import SemanticEmbeddingEngine
from core.topic_discovery import TopicDiscoveryEngine
from core.communication_graph import CommunicationGraphEngine
from core.anomaly_detection import AnomalyDetectionEngine
from core.hidden_connections import HiddenConnectionsEngine

PIPELINE_STAGES = [
    {"id": "archive", "name": "Email Archive", "icon": "database", "desc": "Ingest and validate email repository"},
    {"id": "extraction", "name": "Data Extraction", "icon": "file-text", "desc": "Parse message headers, timestamps, and bodies"},
    {"id": "text_proc", "name": "Text Processing", "icon": "settings", "desc": "Clean noise, strip quotes, remove stopwords"},
    {"id": "entity_ext", "name": "Entity Extraction", "icon": "user-check", "desc": "Identify people, departments, projects, and domains"},
    {"id": "embedding", "name": "Embedding & Similarity", "icon": "share-2", "desc": "Generate semantic vectors and similarity matrices"},
    {"id": "topic_disc", "name": "Topic Discovery", "icon": "tag", "desc": "Extract LDA latent themes and distributions"},
    {"id": "comm_graph", "name": "Communication Graph", "icon": "git-pull-request", "desc": "Construct NetworkX interaction graph and centralities"},
    {"id": "anomaly_det", "name": "Anomaly Detection", "icon": "alert-triangle", "desc": "Detect volume spikes, off-hours, and risk patterns"},
    {"id": "hidden_conn", "name": "Hidden Connections", "icon": "lightbulb", "desc": "Discover indirect bridges, backchannels, and mentorship"}
]

class PipelineResults:
    def __init__(self):
        self.dataset_name: str = ""
        self.total_emails: int = 0
        self.total_people: int = 0
        self.total_topics: int = 0
        self.total_links: int = 0
        self.df: Optional[pd.DataFrame] = None
        self.embedding_engine: Optional[SemanticEmbeddingEngine] = None
        self.topic_engine: Optional[TopicDiscoveryEngine] = None
        self.graph_engine: Optional[CommunicationGraphEngine] = None
        self.anomaly_engine: Optional[AnomalyDetectionEngine] = None
        self.hidden_engine: Optional[HiddenConnectionsEngine] = None
        self.stage_timings: Dict[str, float] = {}
        self.stage_status: Dict[str, str] = {s["id"]: "Pending" for s in PIPELINE_STAGES}

class EmailIntelligencePipeline:
    """
    Executes the 9-stage Email Analysis Pipeline defined in Challenge 8.
    """
    def __init__(self):
        self.results = PipelineResults()

    def run_full_pipeline(
        self,
        dataset_choice: str = "enterprise_phoenix",
        custom_df: Optional[pd.DataFrame] = None,
        sample_size: Optional[int] = None,
        progress_callback: Optional[Callable[[str, int, str], None]] = None
    ) -> PipelineResults:
        """
        Executes all 9 stages in sequence.
        """
        self.results = PipelineResults()
        self.results.dataset_name = dataset_choice

        # Stage 1: Email Archive Ingestion
        t0 = time.time()
        if progress_callback:
            progress_callback("archive", 10, "Ingesting email repository...")
        if custom_df is not None:
            df = custom_df.copy()
        else:
            df = load_dataset(dataset_choice, sample_size=sample_size)
        self.results.df = df
        self.results.total_emails = len(df)
        self.results.stage_timings["archive"] = round(time.time() - t0, 3)
        self.results.stage_status["archive"] = "Done"

        # Stage 2: Data Extraction
        t0 = time.time()
        if progress_callback:
            progress_callback("extraction", 20, "Extracting structured message attributes...")
        if "clean_body" not in df.columns:
            df["clean_body"] = df["body"].fillna("").astype(str)
        if "subject_and_body" not in df.columns:
            df["subject_and_body"] = df["subject"].fillna("") + " " + df["clean_body"]
        self.results.stage_timings["extraction"] = round(time.time() - t0, 3)
        self.results.stage_status["extraction"] = "Done"

        # Stage 3: Text Processing
        t0 = time.time()
        if progress_callback:
            progress_callback("text_proc", 35, "Cleaning noise, quotation headers, and stopwords...")
        # Process sample or full text
        df["cleaned_text"] = df["clean_body"].apply(clean_email_text)
        self.results.stage_timings["text_proc"] = round(time.time() - t0, 3)
        self.results.stage_status["text_proc"] = "Done"

        # Stage 4: Entity Extraction
        t0 = time.time()
        if progress_callback:
            progress_callback("entity_ext", 50, "Extracting people, roles, departments, and entities...")
        # Entity enrichment
        entities_list = [extract_entities(row) for _, row in df.head(100).iterrows()]
        self.results.stage_timings["entity_ext"] = round(time.time() - t0, 3)
        self.results.stage_status["entity_ext"] = "Done"

        # Stage 5: Embedding & Similarity
        t0 = time.time()
        if progress_callback:
            progress_callback("embedding", 65, "Generating TF-IDF + SVD semantic embeddings...")
        emb_engine = SemanticEmbeddingEngine(n_components=32)
        emb_engine.fit_transform(df)
        self.results.embedding_engine = emb_engine
        self.results.stage_timings["embedding"] = round(time.time() - t0, 3)
        self.results.stage_status["embedding"] = "Done"

        # Stage 6: Topic Discovery
        t0 = time.time()
        if progress_callback:
            progress_callback("topic_disc", 75, "Discovering LDA topics and recurring themes...")
        topic_engine = TopicDiscoveryEngine(n_topics=8)
        topic_engine.fit_discover(df)
        self.results.topic_engine = topic_engine
        self.results.total_topics = len(topic_engine.topic_summary)
        self.results.stage_timings["topic_disc"] = round(time.time() - t0, 3)
        self.results.stage_status["topic_disc"] = "Done"

        # Stage 7: Communication Graph
        t0 = time.time()
        if progress_callback:
            progress_callback("comm_graph", 85, "Constructing communication interaction network...")
        graph_engine = CommunicationGraphEngine()
        graph_engine.build_graph(df)
        self.results.graph_engine = graph_engine
        self.results.total_people = len(graph_engine.G.nodes)
        self.results.total_links = len(graph_engine.G.edges)
        self.results.stage_timings["comm_graph"] = round(time.time() - t0, 3)
        self.results.stage_status["comm_graph"] = "Done"

        # Stage 8: Anomaly Detection
        t0 = time.time()
        if progress_callback:
            progress_callback("anomaly_det", 93, "Scanning for behavioral and communication anomalies...")
        anomaly_engine = AnomalyDetectionEngine()
        anomaly_engine.detect_anomalies(df)
        self.results.anomaly_engine = anomaly_engine
        self.results.stage_timings["anomaly_det"] = round(time.time() - t0, 3)
        self.results.stage_status["anomaly_det"] = "Done"

        # Stage 9: Hidden Connections
        t0 = time.time()
        if progress_callback:
            progress_callback("hidden_conn", 100, "Uncovering latent bridges and hidden patterns...")
        hidden_engine = HiddenConnectionsEngine()
        hidden_engine.discover_connections(df, graph_engine.G)
        self.results.hidden_engine = hidden_engine
        self.results.stage_timings["hidden_conn"] = round(time.time() - t0, 3)
        self.results.stage_status["hidden_conn"] = "Results Ready"

        return self.results
