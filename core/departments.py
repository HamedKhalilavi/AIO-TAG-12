"""Join dated department assignments to observed email addresses."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from core.data_loader import EMAIL_ADDRESS, MAX_ARCHIVE_ROWS, PROJECT_ROOT, reject_synthetic_markers, validate_source


ENRON_DIRECTORY = PROJECT_ROOT / "data" / "enron_departments.csv"
ENRON_DIRECTORY_SOURCE = "Enron Legal Department · U.S. Senate hearing, May 15, 2002"
ENRON_DIRECTORY_URL = "https://www.govinfo.gov/content/pkg/CHRG-107shrg84039/pdf/CHRG-107shrg84039.pdf#page=20"
DIRECTORY_COLUMNS = ["email", "department", "valid_from", "valid_until"]
UNVERIFIED_DEPARTMENTS = {"", "-", "n/a", "na", "none", "null", "unknown", "unassigned", "other"}


@dataclass
class DepartmentCoverage:
    source: str
    sender_departments: pd.Series
    sender_counts: pd.DataFrame
    recipient_counts: pd.DataFrame
    link_counts: pd.DataFrame
    total_links: int
    matched_links: int


def read_department_directory(upload, filename: str) -> pd.DataFrame:
    """Read the employee directory as text so identifiers never become numbers."""
    validate_source(Path(filename).name)
    return pd.read_csv(upload, dtype="string", keep_default_na=False, nrows=MAX_ARCHIVE_ROWS + 1)


def _validated_directory(raw: pd.DataFrame, source: str) -> pd.DataFrame:
    if not source.strip():
        raise ValueError("Provide the source of the employee directory.")
    validate_source(source)
    reject_synthetic_markers(raw)
    missing = set(DIRECTORY_COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(f"Directory is missing: {', '.join(sorted(missing))}.")
    if len(raw) == 0 or len(raw) > MAX_ARCHIVE_ROWS:
        raise ValueError(f"The directory must contain 1 to {MAX_ARCHIVE_ROWS:,} rows.")

    directory = raw[DIRECTORY_COLUMNS].copy()
    for col in DIRECTORY_COLUMNS:
        directory[col] = directory[col].astype("string").fillna("").str.strip()
    directory["email"] = directory["email"].str.lower()
    valid_email = (
        directory["email"].str.fullmatch(EMAIL_ADDRESS)
        & ~directory["email"].str.startswith("'")
    )
    if not valid_email.all():
        raise ValueError("Each directory row requires one exact email address.")
    department = directory["department"]
    if (department.str.lower().isin(UNVERIFIED_DEPARTMENTS)
            | department.str.fullmatch(r"[+-]?\d+(?:\.\d+)?")).any():
        raise ValueError("Use documented department names. Numeric codes and placeholders are invalid.")

    for date in ["valid_from", "valid_until"]:
        dates = directory[date].where(directory[date].str.fullmatch(r"\d{4}-\d{2}-\d{2}"))
        directory[date] = pd.to_datetime(dates, format="%Y-%m-%d", errors="coerce", utc=True)
    if (directory["valid_from"].isna() | directory["valid_until"].isna()
            | directory["valid_until"].le(directory["valid_from"])).any():
        raise ValueError("Each directory row requires a valid, increasing YYYY-MM-DD date range.")

    directory = directory.drop_duplicates().sort_values(["email", "valid_from"])
    preceding_end = directory.groupby("email")["valid_until"].shift()
    if directory["valid_from"].lt(preceding_end).any():
        raise ValueError("Department dates overlap for the same email address.")
    return directory


def _match(occurrences: pd.DataFrame, address_column: str, directory: pd.DataFrame) -> pd.Series:
    records = occurrences[["date", address_column]].rename(columns={address_column: "email"})
    records = records.sort_values("date").assign(email=lambda rows: rows["email"].astype("string"))
    time_dtype = records["date"].dtype
    intervals = directory.astype({"valid_from": time_dtype, "valid_until": time_dtype})
    matched = pd.merge_asof(
        records, intervals.sort_values("valid_from"),
        left_on="date", right_on="valid_from", by="email", direction="backward",
    )
    values = matched["department"].where(matched["date"].lt(matched["valid_until"]))
    values.index = records.index
    return values.reindex(occurrences.index)


def analyze_departments(archive: pd.DataFrame, raw: pd.DataFrame, source: str) -> DepartmentCoverage:
    directory = _validated_directory(raw, source)
    senders = _match(archive, "from", directory).rename("sender_department")
    sender_counts = senders.value_counts().rename_axis("Department").reset_index(name="Messages")

    links = archive[["date", "from", "to"]].assign(sender_department=senders)
    links["to"] = links["to"].str.split(", ")
    links = links.explode("to")
    links = links.loc[links["to"].ne("") & links["to"].ne(links["from"])].reset_index(drop=True)
    links["recipient_department"] = _match(links, "to", directory)
    recipient_counts = (
        links["recipient_department"].value_counts()
        .rename_axis("Recipient department").reset_index(name="Recipient links")
    )
    known = links.dropna(subset=["sender_department", "recipient_department"])
    link_counts = (
        known.groupby(["sender_department", "recipient_department"]).size()
        .sort_values(ascending=False).rename("Recipient links").reset_index()
        .rename(columns={
            "sender_department": "Sender department",
            "recipient_department": "Recipient department",
        })
    )
    return DepartmentCoverage(
        source, senders, sender_counts, recipient_counts, link_counts, len(links), len(known)
    )
