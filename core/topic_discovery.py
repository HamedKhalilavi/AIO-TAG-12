import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

from core.text_processing import VECTORIZER_TOKEN_PATTERN, english_stop_words


class TopicDiscoveryEngine:
    def __init__(self, n_topics: int = 8):
        self.n_topics = n_topics
        self.topic_summary = []

    def fit_discover(self, df: pd.DataFrame, text_column: str = "subject_and_body"):
        archive_text = df.get(text_column, df["subject"].fillna("") + " " + df["body"].fillna(""))
        vectorizer = CountVectorizer(
            max_features=2000, stop_words=sorted(english_stop_words()),
            token_pattern=VECTORIZER_TOKEN_PATTERN, min_df=2,
        )
        try:
            vectors = vectorizer.fit_transform(archive_text.fillna(""))
        except ValueError as exc:
            if "no terms remain" not in str(exc).lower() and "empty vocabulary" not in str(exc).lower() and "max_df corresponds" not in str(exc):
                raise
            self.topic_summary = []
            return pd.Series(pd.NA, index=df.index, dtype="string"), []

        informative = vectors.getnnz(axis=1) > 0
        words = vectorizer.get_feature_names_out()
        model = LatentDirichletAllocation(
            n_components=min(self.n_topics, vectors.shape[1], int(informative.sum())),
            random_state=42, max_iter=10, learning_method="online",
        )
        probabilities = model.fit_transform(vectors[informative])
        topic_words = [words[component.argsort()[::-1][:6]].tolist() for component in model.components_]
        labels = [f"{i + 1} · {' / '.join(terms[:2])}" for i, terms in enumerate(topic_words)]
        assignments = pd.Series(pd.NA, index=df.index, dtype="string")
        assignments.loc[informative] = [labels[i] for i in np.argmax(probabilities, axis=1)]
        self.topic_summary = [
            {"Topic": label, "Messages": int(count),
             "Terms": ", ".join(topic_words[labels.index(label)])}
            for label, count in assignments.value_counts().items()
        ]
        return assignments, self.topic_summary

    def get_topic_timeline(self, df: pd.DataFrame) -> pd.DataFrame:
        months = df["date"].dt.strftime("%Y-%m")
        return df.groupby([months, "topic"]).size().unstack(fill_value=0)
