"""Run the same chronological model evaluation used by the dashboard."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from core.data_loader import load_dataset, normalize_archive, read_archive, validate_source
from model.trained_models import evaluate_archive, evaluate_reviewed_labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Local CSV, Parquet, or JSON with real email.")
    parser.add_argument("--source", help="Provenance of the custom archive, included in the report.")
    parser.add_argument("--reviewed-labels", type=Path, help="CSV with reviewed message_id and is_anomaly.")
    args = parser.parse_args()
    if args.archive and not (args.source or "").strip():
        parser.error("--archive requires --source.")

    try:
        if args.archive:
            validate_source(args.source)
            df = normalize_archive(read_archive(args.archive, args.archive.name))
        else:
            df = load_dataset()
        evaluation = evaluate_archive(df)
        report = {
            "source": args.source if args.archive else "Enron Email Corpus · public research sample",
            "ingestion": df.attrs["ingestion"],
            "partitions": json.loads(evaluation.partitions.to_json(orient="records", date_format="iso")),
            "rows_excluded_for_overlap": evaluation.overlap_rows,
            "models": evaluation.metrics,
            "status": evaluation.status or "Temporal outlier evaluation completed.",
        }
        if args.reviewed_labels:
            labels = pd.read_csv(args.reviewed_labels, dtype="string")
            report["reviewed_label_metrics"] = evaluate_reviewed_labels(evaluation, labels)
    except (OSError, ValueError, TypeError) as exc:
        parser.exit(2, f"{exc}\n")

    print(json.dumps(report, indent=2, ensure_ascii=True))
    return 0 if evaluation.metrics else 2


if __name__ == "__main__":
    raise SystemExit(main())
