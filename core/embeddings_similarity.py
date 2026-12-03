import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from core.text_processing import VECTORIZER_TOKEN_PATTERN, english_stop_words


class SemanticEmbeddingEngine:
    """Search the current archive's subject and body text."""

    def __init__(self, n_components: int = 64):
        self.n_components = n_components
        self.vectorizer = TfidfVectorizer(
            max_features=2500, stop_words=sorted(english_stop_words()),
            token_pattern=VECTORIZER_TOKEN_PATTERN, ngram_range=(1, 2),
        )
        self.svd = None
        self.embeddings = None
        self.df = None

    def fit_transform(self, df: pd.DataFrame, text_column: str = "subject_and_body") -> np.ndarray:
        self.df = df
        self.svd = None
        texts = df.get(text_column, df["subject"].fillna("") + " " + df["body"].fillna(""))
        try:
            matrix = self.vectorizer.fit_transform(texts.fillna(""))
        except ValueError as exc:
            if "empty vocabulary" not in str(exc).lower():
                raise
            self.embeddings = np.zeros((len(df), 0))
            return self.embeddings

        components = min(self.n_components, matrix.shape[1] - 1, matrix.shape[0] - 1)
        if components > 1:
            self.svd = TruncatedSVD(n_components=components, random_state=42)
            vectors = self.svd.fit_transform(matrix)
        else:
            vectors = matrix.toarray()
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        self.embeddings = vectors / np.where(norms > 0, norms, 1)
        return self.embeddings

    def _matches(self, vector: np.ndarray, top_k: int, exclude: int = -1) -> list[dict]:
        similarities = cosine_similarity(vector, self.embeddings)[0]
        ranked = np.argsort(-similarities, kind="stable")
        matches = [index for index in ranked if index != exclude and similarities[index] > 0.01]
        rows = self.df.iloc[matches[:top_k]][["subject", "from", "to"]].copy()
        if "topic" in self.df:
            rows["topic"] = self.df.loc[rows.index, "topic"]
        else:
            rows["topic"] = pd.NA
        rows["similarity"] = similarities[matches[:top_k]].round(3)
        return rows.to_dict(orient="records")

    def get_most_related_emails(self, email_idx: int = 0, top_k: int = 5) -> list[dict]:
        if self.embeddings is None or self.embeddings.shape[1] == 0:
            return []
        return self._matches(self.embeddings[email_idx:email_idx + 1], top_k, exclude=email_idx)

    def search_by_query(self, query: str, top_k: int = 5) -> list[dict]:
        if self.embeddings is None or self.embeddings.shape[1] == 0:
            return []
        sparse_query = self.vectorizer.transform([query])
        if sparse_query.nnz == 0:
            return []
        vector = sparse_query.toarray() if self.svd is None else self.svd.transform(sparse_query)
        return self._matches(vector, top_k)
