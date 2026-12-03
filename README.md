# Hidden Connections

Hidden Connections is a local Streamlit app for exploring real email archives. It shows message activity, a sender-to-recipient network, indirect communication paths, topic clusters, related-message search, and behavioral outliers.

The bundled example is a public research sample from the [CMU Enron Email Dataset](https://www.cs.cmu.edu/~enron/). The app can also analyze a verified organization export. See [Dataset guide](data/README.md) for the import schema and provenance.

## Run locally

Create a virtual environment and install the dependencies from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m nltk.downloader -q stopwords
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

The app opens with the public Enron sample. Related email search and topic modeling use the [NLTK English stopwords corpus](https://www.nltk.org/data.html). Install the corpus during setup so analysis can run offline. To run it on a real export, open **Import a real archive**, select a CSV, Parquet, or JSON array of records, and identify its source. CSV export includes headers or review alerts for the selected view. Message bodies are displayed only when you open an individual message.

In **People & Network**, **Departments** shows the source and coverage of documented assignments. Attach a dated HR or directory export to analyze your own organization. The bundled public evidence covers two people in the Enron Legal Department. The interface displays only matches by exact email address and date.

### Private deployment

Restrict access to authorized users through the organization's authenticated HTTPS proxy. Keep the app server on a private interface and store exported reports only in approved locations. Uploaded files are processed in the app session and the application writes neither emails nor model artifacts to disk. Set the proxy request limit to match the Streamlit upload limit of 50 MB. Uploads are also limited to 50,000 records and 60 MiB of decoded body text. The dashboard analyzes archives in batches and does not connect to a live mailbox.

## Reproduce the model evaluation

```powershell
python scripts/train_models.py
python scripts/train_models.py --archive mail.parquet --source "Verified organization export"
python -m unittest discover -v
python scripts/verify_integration.py
```

Isolation Forest and Local Outlier Factor use six message-level features derived from timestamps, recipient counts, and message lengths. The oldest period trains the models, the next period sets thresholds for a 2% alert budget, and the newest period measures alert volume. Rows with overlapping subjects, cleaned content fingerprints, or supplied thread IDs are purged from earlier periods. Scaling for LOF is fitted on training data only. The newest period does not select models or set thresholds.

The bundled Enron sample has no verified anomaly labels. Alert rates describe review volume. Report precision, recall and F1 only when independent reviewers have adjudicated messages in the test period.

```powershell
python scripts/train_models.py --archive mail.parquet --source "Verified organization export" --reviewed-labels reviewed.csv
```

The reviewed CSV requires unique `message_id` and `is_anomaly` fields with both positive and negative labels represented in the test period. These labels are used only for evaluation. The report includes label coverage. Review a representative set of flagged and unflagged messages before interpreting the metrics. The Enron evaluation is historical and a new organization should be assessed on its own archive before operational use.


### Enron reference run

The bundled 10,000 rows yield 5,298 usable messages. After removing 219 earlier messages that overlap across periods, the split has 3,077 training messages, 942 calibration messages, and 1,060 test messages.

| Model | Test alerts | Test alert rate |
| --- | ---: | ---: |
| Isolation Forest | 14 | 1.32% |
| Local Outlier Factor | 30 | 2.83% |
