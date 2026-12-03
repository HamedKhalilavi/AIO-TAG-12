"""Train and check outlier detection on chronological email partitions."""

import hashlib
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_fscore_support
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

from core.text_processing import clean_email_text

MIN_PARTITION_ROWS = 50
TARGET_ALERT_RATE = 0.02
MODELS = ("Isolation Forest", "Local Outlier Factor")
REPLY_PREFIX = re.compile(r"^(?:(?:re|fw|fwd)\s*:\s*)+", re.I)


@dataclass
class AnomalyEvaluation:
    metrics: dict = field(default_factory=dict)
    alerts: pd.DataFrame = field(default_factory=pd.DataFrame)
    predictions: pd.DataFrame = field(default_factory=pd.DataFrame)
    partitions: pd.DataFrame = field(default_factory=pd.DataFrame)
    overlap_rows: int = 0
    status: str = ""


def _fingerprint(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def chronological_partitions(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Purge earlier partitions of threads and repeated content seen later."""
    ordered = df.sort_values("date", kind="stable").copy()
    validation_start = ordered["date"].iloc[len(ordered) * 3 // 5]
    test_start = ordered["date"].iloc[len(ordered) * 4 // 5]
    ordered["partition"] = np.where(
        ordered["date"] >= test_start, 2, np.where(ordered["date"] >= validation_start, 1, 0)
    )

    subjects = ordered["subject"].str.replace(REPLY_PREFIX, "", regex=True)
    subjects = subjects.str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    clean_text = ordered["clean_body"] if "clean_body" in ordered else ordered["body"].map(clean_email_text)
    bodies = clean_text.str.lower()
    content_hashes = bodies.where(bodies.str.len().ge(32)).map(_fingerprint, na_action='ignore')
    group_keys = [subjects.where(subjects.ne("")), content_hashes]
    if "thread_id" in ordered:
        group_keys.append(ordered["thread_id"].where(ordered["thread_id"].ne("")))

    purge = pd.Series(False, index=ordered.index)
    for keys in group_keys:
        latest = ordered["partition"].groupby(keys).transform("max")
        purge |= ordered["partition"].lt(latest)

    return ordered.loc[~purge], int(purge.sum())


def behavioral_features(df: pd.DataFrame) -> pd.DataFrame:
    """Fit-free features derived solely from the observed message."""
    time_of_day = df["date"].dt.hour + df["date"].dt.minute / 60
    angle = 2 * np.pi * time_of_day / 24
    recipient_count = df["to"].map(lambda field: 0 if not field else len(field.split(", ")))
    return pd.DataFrame({
        "utc_hour_sin": np.sin(angle),
        "utc_hour_cos": np.cos(angle),
        "weekend_utc": df["date"].dt.day_of_week.ge(5).astype(int),
        "log_recipients": np.log1p(recipient_count),
        "log_body_length": np.log1p(df["body"].str.len()),
        "log_subject_length": np.log1p(df["subject"].str.len()),
    }, index=df.index)


def evaluate_archive(df: pd.DataFrame) -> AnomalyEvaluation:
    """Fit on early messages, calibrate on later messages, then score the newest."""
    ordered, purged = chronological_partitions(df)
    partitions = [ordered.loc[ordered["partition"].eq(i)] for i in range(3)]
    labels = ["Train", "Calibration", "Test"]
    result = AnomalyEvaluation(
        partitions=pd.DataFrame([
            {"Period": name, "Messages": len(rows), "First (UTC)": rows["date"].min(),
             "Last (UTC)": rows["date"].max()}
            for name, rows in zip(labels, partitions)
        ]),
        overlap_rows=purged,
    )
    if any(len(part) < MIN_PARTITION_ROWS for part in partitions):
        result.status = (
            f"Need at least {MIN_PARTITION_ROWS} usable messages in each time partition "
            "after excluding overlap. Import a larger archive spanning more dates."
        )
        return result

    train, calibration, test = map(behavioral_features, partitions)
    models = {
        MODELS[0]: IsolationForest(n_estimators=150, max_samples=256, random_state=42, n_jobs=1),
        MODELS[1]: make_pipeline(
            RobustScaler(), LocalOutlierFactor(n_neighbors=35, novelty=True)
        ),
    }
    alerts, predictions = [], []
    for name, model in models.items():
        model.fit(train)
        calibration_scores = -model.score_samples(calibration)
        threshold = float(np.quantile(calibration_scores, 1 - TARGET_ALERT_RATE, method="higher"))
        test_scores = -model.score_samples(test)
        calibration_rate = float(np.mean(calibration_scores > threshold))
        flagged = test_scores > threshold
        result.metrics[name] = {
            "calibration_alert_rate": calibration_rate,
            "test_alert_rate": float(np.mean(flagged)),
            "test_alerts": int(flagged.sum()),
            "test_messages": len(test),
            "threshold": threshold,
        }
        flagged_rows = partitions[2].loc[test.index[flagged], ["message_id", "date", "from", "to", "subject"]].copy()
        predictions.append(pd.DataFrame({
            "message_id": partitions[2]["message_id"],
            "model": name,
            "predicted_anomaly": flagged,
        }))
        flagged_rows["model"] = name
        flagged_rows["outlier_score"] = test_scores[flagged]
        alerts.append(flagged_rows.sort_values("outlier_score", ascending=False))

    result.alerts = pd.concat(alerts, ignore_index=True)
    result.predictions = pd.concat(predictions, ignore_index=True)
    return result



def evaluate_reviewed_labels(evaluation: AnomalyEvaluation, labels: pd.DataFrame) -> dict:
    """Measure classification performance on reviewed held-out messages only."""
    if evaluation.predictions.empty:
        raise ValueError("The archive has no usable test predictions.")
    expected = {"message_id", "is_anomaly"}
    if not expected.issubset(labels.columns):
        raise ValueError("The reviewed labels CSV requires message_id and is_anomaly columns.")
    reviewed = labels.loc[:, ["message_id", "is_anomaly"]].copy()
    reviewed["message_id"] = reviewed["message_id"].fillna("").astype(str).str.strip()
    if reviewed["message_id"].eq("").any() or reviewed["message_id"].duplicated().any():
        raise ValueError("Reviewed message IDs must be present and unique.")
    truth = reviewed["is_anomaly"].astype(str).str.strip().str.lower()
    reviewed["is_anomaly"] = truth.map({"true": True, "false": False, "1": True, "0": False})
    if reviewed["is_anomaly"].isna().any():
        raise ValueError("Reviewed labels must be true, false, 1, or 0.")

    joined = evaluation.predictions.merge(reviewed, on="message_id", validate="many_to_one")
    if joined["is_anomaly"].nunique() != 2:
        raise ValueError("Provide both confirmed anomalies and confirmed normal messages in the held-out period.")
    report = {}
    for model, rows in joined.groupby("model", sort=False):
        actual = rows["is_anomaly"].astype(bool)
        predicted = rows["predicted_anomaly"]
        precision, recall, f1, _ = precision_recall_fscore_support(
            actual, predicted, average="binary", zero_division=np.nan
        )
        report[model] = {
            "reviewed_test_messages": len(rows),
            "positive_labels": int(actual.sum()),
            "test_label_coverage": len(rows) / evaluation.metrics[model]["test_messages"],
            "precision": float(precision) if np.isfinite(precision) else None,
            "recall": float(recall) if np.isfinite(recall) else None,
            "f1": float(f1) if np.isfinite(f1) else None,
        }
    return report
