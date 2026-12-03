# Email datasets

| File | Source and use |
| --- | --- |
| `enron_sample_10k.csv` | Existing 10,000-row sample of the public [CMU Enron Email Dataset](https://www.cs.cmu.edu/~enron/). Default dashboard and evaluation input. This sample covers a subset of the archive and has no verified behavioral anomaly labels. |

The Enron loader normalizes dates to UTC and removes missing or invalid timestamps, the sample's January 1, 1980 placeholder, invalid senders and duplicate messages. Recipients in **To** are preserved as a list and used to build the graph. Original source-specific metadata can contain redactions or placeholders. Departments are joined only from sourced organization records. The training archive has no verified anomaly labels.

## Import a verified archive

Use CSV, Parquet, or a JSON array with these columns.

| Column | Contents |
| --- | --- |
| `from` | Sender email address |
| `to` | Recipient email addresses, separated by commas or represented as a list. A message can have no recorded To recipients. |
| `date` | Timestamp. Supply an ISO 8601 timestamp ending in Z or with an explicit UTC offset. Rows with an unspecified timezone are excluded. |
| `subject` | Message subject. Can be empty. |
| `body` | Plain-text message body. Can be empty for header-only exports. |
| `message_id` | Optional stable message ID. Required for joining reviewed labels. |
| `thread_id` | Optional stable thread ID. Supply it when available for more reliable exclusion across evaluation periods. |

The loader rejects recognized synthetic dataset names, legacy message IDs, and explicit synthetic flags in the export. For new sources, verify provenance at import. An email's text alone cannot establish that it came from a real archive.


## Department evidence

`enron_departments.csv` is a small, sourced supplement for the bundled Enron sample. Christian Yoder and Richard B. Sanders describe their work in Enron's Legal Department in the May 15, 2002 U.S. Senate hearing, printed pages 16–17. The email aliases are cross-checked against the Enron archive. The selected date windows limit the analysis to the spans supported by their accounts. [U.S. Senate hearing](https://www.govinfo.gov/content/pkg/CHRG-107shrg84039/pdf/CHRG-107shrg84039.pdf#page=20) · [Archived address alias example](https://terpconnect.umd.edu/~oard/pdf/jasist10.pdf#page=22)

For a different archive, export an auditable CSV directory from HR or the organization's directory service and attach it under **People & Network**. The four required columns are `email`, `department`, `valid_from` and `valid_until`. Enter actual department names. The dates use `YYYY-MM-DD` and define a UTC interval that includes `valid_from` and ends before `valid_until`. If a person changes departments, enter separate dated records with no overlapping intervals for the same address.

An assignment appears only when the email address and date match a directory entry. Sender and recipient coverage is displayed separately. Department-to-department counts include only To links with two matches. Other assignments remain missing, including in CSV exports.
