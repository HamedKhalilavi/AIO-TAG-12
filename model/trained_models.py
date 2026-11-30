import os
import joblib
import pandas as pd
import numpy as np
from typing import Any, Optional, Dict, List, Tuple
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier, LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.cluster import DBSCAN
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATASET_PATH = os.path.abspath(os.path.join(MODEL_DIR, "..", "data", "Cleaned", "enterprise_intelligence_12426.parquet"))

BEHAVIORAL_FEATURES = [
    "hour",
    "body_length",
    "subject_length",
    "sender_email_count",
    "sender_unique_recipients",
    "sender_unique_topics",
    "recipient_email_count"
]

def save_model(model_obj: Any, model_name: str) -> str:
    path = os.path.join(MODEL_DIR, f"{model_name}.joblib")
    joblib.dump(model_obj, path)
    return path

def load_saved_model(model_name: str) -> Optional[Any]:
    path = os.path.join(MODEL_DIR, f"{model_name}.joblib")
    if os.path.exists(path):
        try:
            return joblib.load(path)
        except Exception:
            return None
    return None

def compute_behavioral_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extracts numerical volume and graph interaction metrics from email metadata."""
    feat = pd.DataFrame(index=df.index)
    
    if "hour" in df.columns:
        feat["hour"] = df["hour"].fillna(12).astype(float)
    elif "timestamp" in df.columns:
        feat["hour"] = pd.to_datetime(df["timestamp"], errors="coerce").dt.hour.fillna(12).astype(float)
    else:
        feat["hour"] = 12.0

    feat["body_length"] = df["body"].fillna("").astype(str).str.len().astype(float) if "body" in df.columns else 0.0
    feat["subject_length"] = df["subject"].fillna("").astype(str).str.len().astype(float) if "subject" in df.columns else 0.0

    if "from" in df.columns:
        feat["sender_email_count"] = df.groupby("from")["from"].transform("count").astype(float)
        feat["sender_unique_recipients"] = (
            df.groupby("from")["to"].transform("nunique").astype(float) if "to" in df.columns else 1.0
        )
        feat["sender_unique_topics"] = (
            df.groupby("from")["topic"].transform("nunique").astype(float) if "topic" in df.columns else 1.0
        )
    else:
        feat["sender_email_count"] = 1.0
        feat["sender_unique_recipients"] = 1.0
        feat["sender_unique_topics"] = 1.0

    if "to" in df.columns:
        feat["recipient_email_count"] = df.groupby("to")["to"].transform("count").astype(float)
    else:
        feat["recipient_email_count"] = 1.0

    return feat[BEHAVIORAL_FEATURES]


class AnomalyClassifierManager:
    """
    Unified manager for text-content classifiers and tabular/behavioral anomaly detectors.
    """

    TEXT_MODEL_KEYS = {
        "Logistic Regression": "logistic_regression",
        "Random Forest": "random_forest",
        "Decision Tree": "decision_tree",
        "KNN": "knn"
    }

    BEHAVIORAL_MODEL_KEYS = {
        "Isolation Forest": "behavioral_isolation_forest",
        "One-Class SVM": "behavioral_one_class_svm",
        "Local Outlier Factor": "behavioral_lof",
        "Autoencoder": "behavioral_autoencoder"
    }

    def __init__(self):
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.scaler: Optional[StandardScaler] = None
        self.text_models: Dict[str, Any] = {}
        self.behavioral_models: Dict[str, Any] = {}
        self.metrics: Dict[str, Dict[str, Any]] = {}
        self.behavioral_metrics: Dict[str, Dict[str, Any]] = {}
        self.autoencoder_threshold: float = 2.5
        self.load_all_models()

    def train_text_models(self, df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
        """Trains supervised text classification models on email body."""
        X_raw = df["body"].fillna("").astype(str)
        y = df["is_anomaly"].astype(bool) if "is_anomaly" in df.columns else pd.Series(False, index=df.index)

        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X_raw, y, test_size=0.2, random_state=42, stratify=y if y.nunique() > 1 else None
        )

        self.vectorizer = TfidfVectorizer(max_features=500, ngram_range=(1, 2))
        X_train = self.vectorizer.fit_transform(X_train_raw)
        X_test = self.vectorizer.transform(X_test_raw)

        model_defs = {
            "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=50, random_state=42, class_weight="balanced"),
            "Decision Tree": DecisionTreeClassifier(random_state=42, class_weight="balanced"),
            "KNN": KNeighborsClassifier(n_neighbors=5)
        }

        self.metrics = {}
        for display_name, clf in model_defs.items():
            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_test)

            acc = float(accuracy_score(y_test, y_pred))
            prec = float(precision_score(y_test, y_pred, zero_division=0))
            rec = float(recall_score(y_test, y_pred, zero_division=0))
            f1 = float(f1_score(y_test, y_pred, zero_division=0))
            cm = confusion_matrix(y_test, y_pred).tolist()

            key = self.TEXT_MODEL_KEYS[display_name]
            self.text_models[display_name] = clf
            self.metrics[display_name] = {
                "key": key,
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "f1_score": f1,
                "confusion_matrix": cm,
                "test_samples": int(len(y_test))
            }
            save_model(clf, key)

        save_model(self.vectorizer, "tfidf_vectorizer")
        save_model(self.metrics, "model_metrics")
        return self.metrics

    def train_behavioral_models(self, df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
        """Trains unsupervised and semi-supervised anomaly detectors on numerical features."""
        X_feat = compute_behavioral_features(df)
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X_feat)

        # 1. Isolation Forest
        iso = IsolationForest(contamination=0.01, random_state=42)
        iso.fit(X_scaled)
        iso_preds = iso.predict(X_scaled)
        self.behavioral_models["Isolation Forest"] = iso

        # 2. One-Class SVM (trained on inlier candidates)
        normal_mask = (iso_preds == 1) if "is_anomaly" not in df.columns else (df["is_anomaly"] == False)
        X_normal = X_scaled[normal_mask] if np.sum(normal_mask) > 10 else X_scaled
        svm = OneClassSVM(kernel="rbf", gamma="scale", nu=0.01)
        svm.fit(X_normal)
        svm_preds = svm.predict(X_scaled)
        self.behavioral_models["One-Class SVM"] = svm

        # 3. Local Outlier Factor with novelty detection enabled
        lof = LocalOutlierFactor(n_neighbors=20, contamination=0.01, novelty=True)
        lof.fit(X_scaled)
        lof_preds = lof.predict(X_scaled)
        self.behavioral_models["Local Outlier Factor"] = lof

        # 4. Autoencoder via MLPRegressor
        ae = MLPRegressor(hidden_layer_sizes=(4, 2, 4), max_iter=250, random_state=42)
        ae.fit(X_scaled, X_scaled)
        recon = ae.predict(X_scaled)
        errors = np.mean((X_scaled - recon) ** 2, axis=1)
        self.autoencoder_threshold = float(np.percentile(errors, 99.0))
        ae_preds = np.where(errors > self.autoencoder_threshold, -1, 1)
        self.behavioral_models["Autoencoder"] = ae

        # 5. DBSCAN reference clustering
        dbscan = DBSCAN(eps=1.5, min_samples=10)
        db_clusters = dbscan.fit_predict(X_scaled)

        total = len(df)
        self.behavioral_metrics = {
            "Isolation Forest": {
                "outliers_detected": int(np.sum(iso_preds == -1)),
                "outlier_rate": round(float(np.sum(iso_preds == -1) / total), 4)
            },
            "One-Class SVM": {
                "outliers_detected": int(np.sum(svm_preds == -1)),
                "outlier_rate": round(float(np.sum(svm_preds == -1) / total), 4)
            },
            "Local Outlier Factor": {
                "outliers_detected": int(np.sum(lof_preds == -1)),
                "outlier_rate": round(float(np.sum(lof_preds == -1) / total), 4)
            },
            "Autoencoder": {
                "outliers_detected": int(np.sum(ae_preds == -1)),
                "outlier_rate": round(float(np.sum(ae_preds == -1) / total), 4),
                "threshold": round(self.autoencoder_threshold, 4)
            },
            "DBSCAN": {
                "noise_points": int(np.sum(db_clusters == -1)),
                "clusters_found": int(len(set(db_clusters) - {-1}))
            }
        }

        save_model(self.scaler, "feature_scaler")
        save_model(iso, self.BEHAVIORAL_MODEL_KEYS["Isolation Forest"])
        save_model(svm, self.BEHAVIORAL_MODEL_KEYS["One-Class SVM"])
        save_model(lof, self.BEHAVIORAL_MODEL_KEYS["Local Outlier Factor"])
        save_model(ae, self.BEHAVIORAL_MODEL_KEYS["Autoencoder"])
        save_model({
            "metrics": self.behavioral_metrics,
            "autoencoder_threshold": self.autoencoder_threshold
        }, "behavioral_metrics")

        return self.behavioral_metrics

    def train_all_models(
        self,
        df: Optional[pd.DataFrame] = None,
        parquet_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """Runs full training pipeline for both text classifiers and behavioral models."""
        if df is None:
            path = parquet_path or DEFAULT_DATASET_PATH
            if not os.path.exists(path):
                path = os.path.join("data", "Cleaned", "enterprise_intelligence_12426.parquet")
            df = pd.read_parquet(path)

        text_metrics = self.train_text_models(df)
        behavioral_metrics = self.train_behavioral_models(df)
        return {
            "text_models": text_metrics,
            "behavioral_models": behavioral_metrics
        }

    def load_all_models(self) -> bool:
        """Loads all serialized models, scaler, and vectorizer from disk."""
        self.vectorizer = load_saved_model("tfidf_vectorizer")
        self.scaler = load_saved_model("feature_scaler")

        saved_text_metrics = load_saved_model("model_metrics")
        if saved_text_metrics:
            self.metrics = saved_text_metrics

        saved_beh_pkg = load_saved_model("behavioral_metrics")
        if saved_beh_pkg:
            self.behavioral_metrics = saved_beh_pkg.get("metrics", {})
            self.autoencoder_threshold = saved_beh_pkg.get("autoencoder_threshold", 2.5)

        for name, key in self.TEXT_MODEL_KEYS.items():
            clf = load_saved_model(key)
            if clf is not None:
                self.text_models[name] = clf

        for name, key in self.BEHAVIORAL_MODEL_KEYS.items():
            clf = load_saved_model(key)
            if clf is not None:
                self.behavioral_models[name] = clf

        return self.is_ready()

    def is_ready(self) -> bool:
        return (
            self.vectorizer is not None
            and len(self.text_models) > 0
            and self.scaler is not None
            and len(self.behavioral_models) > 0
        )

    # Compatibility alias for existing callers
    @property
    def models(self) -> Dict[str, Any]:
        return self.text_models

    def predict_single(self, text: str, model_name: str = "Random Forest") -> Dict[str, Any]:
        """Inference for a single email text."""
        if self.vectorizer is None or len(self.text_models) == 0:
            return {"error": "Text models not initialized", "is_anomaly": False, "confidence": 0.0}

        clf = self.text_models.get(model_name) or list(self.text_models.values())[0]
        vec = self.vectorizer.transform([text])
        prediction = bool(clf.predict(vec)[0])

        if hasattr(clf, "predict_proba"):
            probs = clf.predict_proba(vec)[0]
            confidence = float(probs[1] if len(probs) > 1 else probs[0])
        else:
            confidence = 1.0 if prediction else 0.0

        cx = vec.tocoo()
        feature_names = self.vectorizer.get_feature_names_out()
        detected_keywords = [feature_names[i] for i in cx.col]

        return {
            "model_used": model_name,
            "is_anomaly": prediction,
            "confidence": round(confidence, 4),
            "anomaly_risk": "HIGH" if prediction else ("MEDIUM" if confidence > 0.35 else "LOW"),
            "detected_keywords": detected_keywords[:10]
        }

    def predict_all_models(self, text: str) -> Dict[str, Dict[str, Any]]:
        """Inference across all text classification models."""
        return {name: self.predict_single(text, model_name=name) for name in self.text_models.keys()}

    def predict_behavioral_single(self, features_dict: Dict[str, float]) -> Dict[str, Any]:
        """Evaluates behavioral anomaly detectors on a single numerical feature vector."""
        if self.scaler is None or len(self.behavioral_models) == 0:
            return {"error": "Behavioral models not initialized"}

        vals = [float(features_dict.get(k, 0.0)) for k in BEHAVIORAL_FEATURES]
        X_df = pd.DataFrame([vals], columns=BEHAVIORAL_FEATURES)
        X_vec = self.scaler.transform(X_df)

        results = {}
        for name, clf in self.behavioral_models.items():
            if name == "Autoencoder":
                recon = clf.predict(X_vec)
                err = float(np.mean((X_vec - recon) ** 2))
                is_anom = err > self.autoencoder_threshold
                results[name] = {
                    "is_anomaly": is_anom,
                    "reconstruction_error": round(err, 4),
                    "threshold": round(self.autoencoder_threshold, 4)
                }
            else:
                pred = int(clf.predict(X_vec)[0])
                results[name] = {
                    "is_anomaly": (pred == -1),
                    "raw_prediction": pred
                }

        votes = sum(1 for v in results.values() if v.get("is_anomaly"))
        return {
            "features": features_dict,
            "model_votes": results,
            "anomalies_flagged": votes,
            "consensus_anomaly": (votes >= 2)
        }

    def predict_dataframe(
        self,
        df: pd.DataFrame,
        model_name: str = "Random Forest",
        text_column: str = "body"
    ) -> pd.DataFrame:
        """Annotates dataframe with both text and behavioral predictions."""
        out_df = df.copy()

        # Text predictions
        if self.vectorizer is not None and model_name in self.text_models and text_column in df.columns:
            clf = self.text_models[model_name]
            texts = df[text_column].fillna("").astype(str)
            vecs = self.vectorizer.transform(texts)
            preds = clf.predict(vecs)
            out_df["ml_predicted_anomaly"] = preds
            if hasattr(clf, "predict_proba"):
                probs = clf.predict_proba(vecs)
                out_df["ml_anomaly_confidence"] = probs[:, 1] if probs.shape[1] > 1 else probs[:, 0]
            else:
                out_df["ml_anomaly_confidence"] = preds.astype(float)

        # Behavioral predictions (Isolation Forest)
        if self.scaler is not None and "Isolation Forest" in self.behavioral_models:
            X_feat = compute_behavioral_features(df)
            X_scaled = self.scaler.transform(X_feat)
            iso = self.behavioral_models["Isolation Forest"]
            out_df["behavioral_anomaly"] = (iso.predict(X_scaled) == -1)

        return out_df

anomaly_classifier_manager = AnomalyClassifierManager()
