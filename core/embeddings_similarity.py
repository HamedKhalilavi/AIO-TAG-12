import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity

class SemanticEmbeddingEngine:
    """
    Computes text embeddings and semantic similarity scores across email archives.
    """
    def __init__(self, n_components: int = 64):
        self.n_components = n_components
        self.vectorizer = TfidfVectorizer(max_features=2500, stop_words="english", ngram_range=(1, 2))
        self.svd = TruncatedSVD(n_components=n_components, random_state=42)
        self.embeddings: Optional[np.ndarray] = None
        self.df: Optional[pd.DataFrame] = None

    def fit_transform(self, df: pd.DataFrame, text_column: str = "subject_and_body") -> np.ndarray:
        """
        Fits TF-IDF and SVD on email texts to generate normalized dense embeddings.
        """
        self.df = df
        if text_column not in df.columns:
            texts = (df["subject"].fillna("") + " " + df["body"].fillna("")).tolist()
        else:
            texts = df[text_column].fillna("").tolist()

        tfidf_matrix = self.vectorizer.fit_transform(texts)

        # Handle cases where n_features is smaller than n_components
        actual_comp = min(self.n_components, tfidf_matrix.shape[1] - 1)
        if actual_comp > 1:
            self.svd = TruncatedSVD(n_components=actual_comp, random_state=42)
            dense_vectors = self.svd.fit_transform(tfidf_matrix)
        else:
            dense_vectors = tfidf_matrix.toarray()

        # Normalize L2 norm
        norms = np.linalg.norm(dense_vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.embeddings = dense_vectors / norms
        return self.embeddings

    def get_most_related_emails(self, email_idx: int = 0, top_k: int = 5) -> List[Dict]:
        """
        Returns top-k most semantically similar emails for a given index.
        """
        if self.embeddings is None or self.df is None or len(self.df) == 0:
            return []

        target_vec = self.embeddings[email_idx].reshape(1, -1)
        sims = cosine_similarity(target_vec, self.embeddings)[0]

        # Exclude self
        indices = np.argsort(sims)[::-1]
        results = []
        for idx in indices:
            if idx == email_idx:
                continue
            row = self.df.iloc[idx]
            results.append({
                "index": int(idx),
                "message_id": row.get("message_id", f"msg-{idx}"),
                "subject": str(row.get("subject", "No Subject")),
                "from": str(row.get("from", "")),
                "to": str(row.get("to", "")),
                "sender_name": str(row.get("sender_name", "")),
                "topic": str(row.get("topic", "")),
                "similarity": round(float(sims[idx]), 2),
                "snippet": str(row.get("body", ""))[:120]
            })
            if len(results) >= top_k:
                break
        return results

    def search_by_query(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        Embeds a text query and finds nearest emails in semantic space.
        """
        if self.embeddings is None or self.df is None:
            return []

        q_tfidf = self.vectorizer.transform([query])
        if hasattr(self.svd, "components_"):
            q_vec = self.svd.transform(q_tfidf)
        else:
            q_vec = q_tfidf.toarray()

        norm = np.linalg.norm(q_vec)
        if norm > 0:
            q_vec = q_vec / norm

        sims = cosine_similarity(q_vec, self.embeddings)[0]
        indices = np.argsort(sims)[::-1][:top_k]

        results = []
        for idx in indices:
            row = self.df.iloc[idx]
            results.append({
                "index": int(idx),
                "message_id": row.get("message_id", f"msg-{idx}"),
                "subject": str(row.get("subject", "No Subject")),
                "from": str(row.get("from", "")),
                "to": str(row.get("to", "")),
                "sender_name": str(row.get("sender_name", "")),
                "topic": str(row.get("topic", "")),
                "similarity": round(float(sims[idx]), 2),
                "snippet": str(row.get("body", ""))[:120]
            })
        return results

    def get_2d_projection(self) -> np.ndarray:
        """
        Projects high-dim embeddings into 2D space for visualization.
        """
        if self.embeddings is None:
            return np.zeros((0, 2))
        svd2 = TruncatedSVD(n_components=2, random_state=42)
        return svd2.fit_transform(self.embeddings)
