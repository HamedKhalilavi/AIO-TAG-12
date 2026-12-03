import pandas as pd

from model.trained_models import evaluate_archive


class AnomalyDetectionEngine:
    """Identify statistical outliers on the archive's held-out period."""

    def __init__(self):
        self.anomalies = []
        self.evaluation = None

    def detect_anomalies(self, df: pd.DataFrame) -> list[dict]:
        self.evaluation = evaluate_archive(df)
        self.anomalies = self.evaluation.alerts.to_dict(orient="records")
        return self.anomalies
