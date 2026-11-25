import os
import joblib
import pandas as pd
import numpy as np
from typing import Any, Optional, Dict, List, Tuple
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATASET_PATH = os.path.abspath(os.path.join(MODEL_DIR, "..", "data", "Cleaned", "enterprise_intelligence_12426.parquet"))

def save_model(model_obj: Any, model_name: str) -> str:
    """Saves a model or vectorizer to the model directory."""
    path = os.path.join(MODEL_DIR, f"{model_name}.joblib")
    joblib.dump(model_obj, path)
    return path

def load_saved_model(model_name: str) -> Optional[Any]:
    """Loads a serialized model if it exists."""
    path = os.path.join(MODEL_DIR, f"{model_name}.joblib")
    if os.path.exists(path):
        try:
            return joblib.load(path)
        except Exception:
            return None
    return None

class AnomalyClassifierManager:
    """
    Unified manager for the 4 Supervised ML Anomaly Detection Classifiers:
    1. Logistic Regression
    2. Random Forest
    3. Decision Tree
    4. K-Nearest Neighbors (KNN)
    """

    MODEL_KEYS = {
        "Logistic Regression": "logistic_regression",
        "Random Forest": "random_forest",
        "Decision Tree": "decision_tree",
        "KNN": "knn"
    }

    def __init__(self):
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.models: Dict[str, Any] = {}
        self.metrics: Dict[str, Dict[str, Any]] = {}
        self.load_all_models()

    def train_all_models(
        self,
        df: Optional[pd.DataFrame] = None,
        parquet_path: Optional[str] = None
    ) -> Dict[str, Dict[str, Any]]:
        """
        Trains all 4 models on email body text predicting `is_anomaly`.
        Saves trained artifacts and metrics to the model directory.
        """
        if df is None:
            path = parquet_path or DEFAULT_DATASET_PATH
            if not os.path.exists(path):
                # Fallback to relative path
                path = os.path.join("data", "Cleaned", "enterprise_intelligence_12426.parquet")
            df = pd.read_parquet(path)

        if "is_anomaly" not in df.columns or "body" not in df.columns:
            raise ValueError("Dataset must contain 'is_anomaly' and 'body' columns.")

        # Prepare X and y
        X_raw = df["body"].fillna("").astype(str)
        y = df["is_anomaly"].astype(bool)

        # Stratified train/test split (80/20) matching students methodology
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X_raw, y, test_size=0.2, random_state=42, stratify=y
        )

        # TF-IDF Vectorization: n-grams (1, 2) up to 500 features
        self.vectorizer = TfidfVectorizer(max_features=500, ngram_range=(1, 2))
        X_train = self.vectorizer.fit_transform(X_train_raw)
        X_test = self.vectorizer.transform(X_test_raw)

        # Define model architectures
        model_defs = {
            "Logistic Regression": LogisticRegression(
                max_iter=1000, class_weight="balanced", random_state=42
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=50, random_state=42, class_weight="balanced"
            ),
            "Decision Tree": DecisionTreeClassifier(
                random_state=42, class_weight="balanced"
            ),
            "KNN": KNeighborsClassifier(
                n_neighbors=5
            )
        }

        self.metrics = {}
        self.models = {}

        for display_name, clf in model_defs.items():
            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_test)

            acc = float(accuracy_score(y_test, y_pred))
            prec = float(precision_score(y_test, y_pred, zero_division=0))
            rec = float(recall_score(y_test, y_pred, zero_division=0))
            f1 = float(f1_score(y_test, y_pred, zero_division=0))
            cm = confusion_matrix(y_test, y_pred).tolist()

            key = self.MODEL_KEYS[display_name]
            self.models[display_name] = clf
            self.metrics[display_name] = {
                "key": key,
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "f1_score": f1,
                "confusion_matrix": cm,
                "test_samples": int(len(y_test)),
                "anomalies_detected": int(np.sum(y_pred))
            }

            # Save model
            save_model(clf, key)

        # Save vectorizer & metrics
        save_model(self.vectorizer, "tfidf_vectorizer")
        save_model(self.metrics, "model_metrics")

        return self.metrics

    def load_all_models(self) -> bool:
        """Loads serialized models and vectorizer if available."""
        self.vectorizer = load_saved_model("tfidf_vectorizer")
        saved_metrics = load_saved_model("model_metrics")
        if saved_metrics:
            self.metrics = saved_metrics

        loaded_any = False
        for display_name, key in self.MODEL_KEYS.items():
            clf = load_saved_model(key)
            if clf is not None:
                self.models[display_name] = clf
                loaded_any = True

        return loaded_any and (self.vectorizer is not None)

    def is_ready(self) -> bool:
        """Checks if models and vectorizer are loaded and ready for inference."""
        return self.vectorizer is not None and len(self.models) > 0

    def predict_single(
        self,
        text: str,
        model_name: str = "Random Forest"
    ) -> Dict[str, Any]:
        """
        Runs inference on a single text string using the specified model.
        """
        if not self.is_ready():
            return {
                "error": "Models are not trained or loaded yet.",
                "is_anomaly": False,
                "confidence": 0.0,
                "model_used": model_name
            }

        clf = self.models.get(model_name)
        if clf is None:
            # Fallback to first available
            model_name = list(self.models.keys())[0]
            clf = self.models[model_name]

        vec = self.vectorizer.transform([text])
        prediction = bool(clf.predict(vec)[0])

        confidence = 0.5
        if hasattr(clf, "predict_proba"):
            probs = clf.predict_proba(vec)[0]
            confidence = float(probs[1] if len(probs) > 1 else probs[0])
        else:
            confidence = 1.0 if prediction else 0.0

        # Extract matching features
        feature_names = self.vectorizer.get_feature_names_out()
        cx = vec.tocoo()
        detected_keywords = [feature_names[i] for i in cx.col]

        return {
            "model_used": model_name,
            "is_anomaly": prediction,
            "confidence": round(confidence, 4),
            "anomaly_risk": "HIGH" if prediction else ("MEDIUM" if confidence > 0.3 else "LOW"),
            "detected_keywords": detected_keywords[:10]
        }

    def predict_all_models(self, text: str) -> Dict[str, Dict[str, Any]]:
        """
        Runs inference on text across all 4 models and returns side-by-side results.
        """
        results = {}
        for name in self.models.keys():
            results[name] = self.predict_single(text, model_name=name)
        return results

    def predict_dataframe(
        self,
        df: pd.DataFrame,
        model_name: str = "Random Forest",
        text_column: str = "body"
    ) -> pd.DataFrame:
        """
        Applies model prediction on a DataFrame column and returns an annotated copy.
        """
        if not self.is_ready() or text_column not in df.columns:
            return df

        clf = self.models.get(model_name)
        if clf is None:
            clf = list(self.models.values())[0]

        texts = df[text_column].fillna("").astype(str)
        vecs = self.vectorizer.transform(texts)
        preds = clf.predict(vecs)

        out_df = df.copy()
        out_df["ml_predicted_anomaly"] = preds

        if hasattr(clf, "predict_proba"):
            probs = clf.predict_proba(vecs)
            out_df["ml_anomaly_confidence"] = probs[:, 1] if probs.shape[1] > 1 else probs[:, 0]
        else:
            out_df["ml_anomaly_confidence"] = preds.astype(float)

        return out_df

# Global singleton instance for easy import across modules
anomaly_classifier_manager = AnomalyClassifierManager()
