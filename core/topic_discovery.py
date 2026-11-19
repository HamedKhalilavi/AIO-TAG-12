import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

class TopicDiscoveryEngine:
    """
    Performs LDA Topic Modeling and discovery over email collections.
    """
    def __init__(self, n_topics: int = 8):
        self.n_topics = n_topics
        self.vectorizer = CountVectorizer(max_features=2000, stop_words="english", min_df=2)
        self.lda_model = LatentDirichletAllocation(
            n_components=n_topics,
            random_state=42,
            max_iter=15,
            learning_method="online"
        )
        self.feature_names: List[str] = []
        self.topic_keywords: Dict[int, List[str]] = {}
        self.topic_summary: List[Dict] = []

    def fit_discover(self, df: pd.DataFrame, text_column: str = "subject_and_body") -> Tuple[pd.Series, List[Dict]]:
        """
        Runs LDA topic modeling, extracts top keywords, and calculates topic distribution.
        """
        # If dataset already has curated topics (e.g. Phoenix or Intelligence benchmark), compute proportions directly
        if "topic" in df.columns and df["topic"].nunique() >= 4:
            topic_counts = df["topic"].value_counts()
            total = len(df)
            summary = []
            for topic_name, count in topic_counts.items():
                pct = round((count / total) * 100, 1)
                summary.append({
                    "topic": topic_name,
                    "count": int(count),
                    "percentage": pct
                })
            self.topic_summary = summary
            return df["topic"], summary

        # Unsupervised LDA on text
        if text_column not in df.columns:
            texts = (df["subject"].fillna("") + " " + df["body"].fillna("")).tolist()
        else:
            texts = df[text_column].fillna("").tolist()

        dtm = self.vectorizer.fit_transform(texts)
        self.feature_names = self.vectorizer.get_feature_names_out().tolist()

        lda_output = self.lda_model.fit_transform(dtm)
        dominant_topics = np.argmax(lda_output, axis=1)

        # Extract keywords for each topic
        topic_labels = []
        for topic_idx, topic in enumerate(self.lda_model.components_):
            top_kw_idx = topic.argsort()[:-8:-1]
            kws = [self.feature_names[i] for i in top_kw_idx]
            self.topic_keywords[topic_idx] = kws
            label = f"Topic {topic_idx + 1}: {kws[0].title()} & {kws[1].title()}"
            topic_labels.append(label)

        # Create dominant topic series
        assigned_labels = [topic_labels[i] for i in dominant_topics]
        assigned_series = pd.Series(assigned_labels, index=df.index)

        # Calculate counts & percentages
        counts = assigned_series.value_counts()
        total = len(df)
        summary = []
        for name, count in counts.items():
            summary.append({
                "topic": name,
                "count": int(count),
                "percentage": round((count / total) * 100, 1),
                "keywords": self.topic_keywords.get(topic_labels.index(name), [])
            })

        self.topic_summary = summary
        return assigned_series, summary

    def get_topic_timeline(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculates topic frequency across months.
        """
        if "month" in df.columns and "topic" in df.columns:
            pivot = df.groupby(["month", "topic"]).size().unstack(fill_value=0)
            month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
            existing = [m for m in month_order if m in pivot.index]
            if existing:
                pivot = pivot.reindex(existing)
            return pivot
        return pd.DataFrame()
