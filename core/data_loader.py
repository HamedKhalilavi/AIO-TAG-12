"""Read and validate real, structured email archives."""

import re
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENRON_PATH = PROJECT_ROOT / "data" / "enron_sample_10k.csv"
REQUIRED_COLUMNS = {"from", "to", "subject", "body", "date"}
SUPPORTED_FORMATS = {".csv", ".parquet", ".json"}
MAX_ARCHIVE_ROWS = 50_000
MAX_ARCHIVE_BODY_BYTES = 60 * 1024 * 1024
EMAIL_ADDRESS = re.compile(r"[A-Z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Z0-9-]+(?:\.[A-Z0-9-]+)+", re.I)
KNOWN_SYNTHETIC_IDS = r"^(?:msg-phoenix-|msg-intel-|sinabis-)"
KNOWN_SYNTHETIC_SOURCES = r"sinabis|synthetic[-_ ]emails|enterprise[_-](?:phoenix|intelligence)|email_anomaly_detection_dataset"


def _addresses(value: str) -> list[str]:
    return list(dict.fromkeys(match.lstrip("'").lower() for match in EMAIL_ADDRESS.findall(value)))


def validate_source(source: str):
    if re.search(KNOWN_SYNTHETIC_SOURCES, source, flags=re.I):
        raise ValueError("This source matches a known synthetic dataset.")


def read_archive(source, filename: str) -> pd.DataFrame:
    """Read an archive within the interactive processing limit."""
    validate_source(Path(filename).name)
    suffix = Path(filename).suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(source, nrows=MAX_ARCHIVE_ROWS + 1)
    elif suffix == ".parquet":
        import pyarrow.parquet as pq

        parquet = pq.ParquetFile(source)
        if parquet.metadata.num_rows > MAX_ARCHIVE_ROWS:
            raise ValueError(f"Export a date range with at most {MAX_ARCHIVE_ROWS:,} rows.")
        df = parquet.read().to_pandas()
    elif suffix == ".json":
        df = pd.read_json(source, convert_dates=False)
    else:
        raise ValueError("Upload an email archive in CSV, Parquet, or JSON format.")
    if len(df) > MAX_ARCHIVE_ROWS:
        raise ValueError(f"Export a date range with at most {MAX_ARCHIVE_ROWS:,} rows.")
    return df


def reject_synthetic_markers(raw: pd.DataFrame) -> None:
    for column in raw.columns:
        name = str(column).lower().replace("_", "-")
        if name in {"x-synthetic-data", "synthetic-data", "is-synthetic"}:
            values = raw[column].fillna("").astype(str).str.strip().str.lower()
            if (~values.isin(["", "false", "0", "no", "real"])).any():
                raise ValueError("The archive contains messages marked as synthetic.")


def normalize_archive(raw: pd.DataFrame, *, enron: bool = False) -> pd.DataFrame:
    """Keep observed metadata and report unusable or duplicate rows."""
    missing = REQUIRED_COLUMNS.difference(raw.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}.")
    if len(raw) > MAX_ARCHIVE_ROWS:
        raise ValueError(f"Export a date range with at most {MAX_ARCHIVE_ROWS:,} rows.")

    reject_synthetic_markers(raw)

    ids = raw.get("message_id", pd.Series("", index=raw.index)).fillna("").astype(str).str.strip()
    if ids.str.contains(KNOWN_SYNTHETIC_IDS, case=False, regex=True).any():
        raise ValueError("The archive contains message identifiers from a known synthetic dataset.")

    df = raw[sorted(REQUIRED_COLUMNS)].copy()
    for col in ["from", "to", "subject", "body"]:
        df[col] = df[col].fillna("").astype(str)
    text_size = df["body"].str.encode("utf-8").str.len().sum()
    if text_size > MAX_ARCHIVE_BODY_BYTES:
        raise ValueError("The decoded email bodies exceed 60 MiB. Export a smaller date range.")
    df["from"] = df["from"].map(lambda value: next(iter(_addresses(value)), ""))
    recipients = df["to"].map(_addresses)
    if enron:
        recipients = recipients.map(lambda addresses: [a for a in addresses if a != "no_address@enron.com"])
    df["to"] = recipients.map(", ".join)
    date_text = df["date"].astype(str).str.strip()
    explicit_offset = date_text.str.contains(r"(?:[Zz]|[+-]\d{2}:?\d{2})$", regex=True)
    df["date"] = pd.to_datetime(date_text.where(explicit_offset), format="mixed", utc=True, errors="coerce")
    if enron:
        # The local Enron export uses this date as a sentinel for undated rows.
        df.loc[df["date"] == pd.Timestamp("1980-01-01", tz="UTC"), "date"] = pd.NaT
    df["message_id"] = ids
    if "thread_id" in raw:
        df["thread_id"] = raw["thread_id"].fillna("").astype(str).str.strip()

    valid = df["from"].ne("") & df["date"].notna()
    df = df.loc[valid].sort_values("date", kind="stable")
    repeated_id = df["message_id"].ne("") & df["message_id"].duplicated()
    df = df.loc[~repeated_id].drop_duplicates(subset=["from", "to", "date", "subject", "body"])
    df = df.reset_index(drop=True)
    if df.empty:
        raise ValueError("The archive contains no messages with a valid sender and timestamp.")
    df.attrs["ingestion"] = {
        "source_rows": len(raw),
        "invalid_rows": int((~valid).sum()),
        "duplicate_rows": int(valid.sum()) - len(df),
    }
    return df


def load_dataset(choice: str = "enron_subset", sample_size: int | None = None) -> pd.DataFrame:
    if choice != "enron_subset":
        raise ValueError(f"Unknown built-in archive: {choice}.")
    df = normalize_archive(read_archive(ENRON_PATH, ENRON_PATH.name), enron=True)
    if sample_size is not None and sample_size < 1:
        raise ValueError("Sample size must be at least one message.")
    return df if sample_size is None else df.head(sample_size).copy()
