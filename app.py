import pandas as pd
import plotly.express as px
import streamlit as st

from core.data_loader import MAX_ARCHIVE_ROWS, SUPPORTED_FORMATS, read_archive
from core.departments import ENRON_DIRECTORY_SOURCE, ENRON_DIRECTORY_URL, read_department_directory
from core.pipeline import EmailIntelligencePipeline
from model.trained_models import TARGET_ALERT_RATE

st.set_page_config(page_title="Hidden Connections", page_icon="✉", layout="wide")

PAGES = ["Overview", "People & Network", "Topics", "Related Emails", "Anomalies", "Archive", "Pipeline"]
ENRON_SOURCE = "Enron Email Corpus · public research sample"


def analyze(raw=None, name=ENRON_SOURCE):
    progress = st.progress(0, text="Reading the archive")
    try:
        result = EmailIntelligencePipeline().run_full_pipeline(
            dataset_choice="enron_subset" if raw is None else name,
            custom_df=raw,
            progress_callback=lambda _stage, percent, title: progress.progress(percent, text=title),
        )
    finally:
        progress.empty()
    st.session_state["analysis"] = result
    st.session_state["source"] = name


def export_csv(df: pd.DataFrame) -> bytes:
    def spreadsheet_value(value):
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + value
        return value

    safe = df.copy()
    for col in safe.select_dtypes(include=["object", "string"]):
        safe[col] = safe[col].map(spreadsheet_value)
    return safe.to_csv(index=False).encode("utf-8-sig")


def show_table(df: pd.DataFrame):
    st.dataframe(df, hide_index=True, width="stretch")


def show_overview(result):
    df = result.df
    cards = st.columns(4)
    for card, label, value in zip(
        cards, ["Messages", "Contacts", "Directed links", "Discovered topics"],
        [result.total_emails, result.total_people, result.total_links, result.total_topics],
    ):
        card.metric(label, f"{value:,}")

    left, right = st.columns([1.7, 1])
    with left:
        st.subheader("Email activity")
        activity = df.groupby(df["date"].dt.strftime("%Y-%m")).size().rename("Messages").reset_index()
        chart = px.area(activity, x="date", y="Messages", labels={"date": "Month (UTC)"})
        chart.update_traces(line_color="#4ed8c2", fillcolor="rgba(78,216,194,.16)")
        chart.update_layout(height=310, margin={"l": 8, "r": 8, "t": 16, "b": 8})
        st.plotly_chart(chart, width="stretch")
    with right:
        st.subheader("Most active contacts")
        show_table(pd.DataFrame(result.graph_engine.top_communicators[:7]))

    info = df.attrs["ingestion"]
    st.caption(
        f"{info['source_rows']:,} input rows · {info['invalid_rows']:,} invalid sender/date rows · "
        f"{info['duplicate_rows']:,} duplicates removed · Links use To recipients."
    )


def show_departments(result):
    st.subheader("Departments")
    with st.expander("Attach a dated employee directory"):
        with st.form("department-directory"):
            upload = st.file_uploader("Employee directory CSV", type=["csv"], key="department-file")
            source = st.text_input("Directory source and version", key="department-source")
            st.caption("Use department names and the documented dates for each address.")
            submitted = st.form_submit_button("Attach directory")
        if submitted:
            if upload is None:
                st.error("Choose the verified directory CSV.")
            else:
                try:
                    directory = read_department_directory(upload, upload.name)
                    result.attach_department_directory(directory, source.strip())
                except (OSError, ValueError, TypeError) as exc:
                    st.error(str(exc))

    coverage = result.departments
    if coverage is None:
        st.info("Department data is unavailable for this archive.")
        domains = result.df["from"].str.rsplit("@", n=1).str[-1]
        st.caption("Sender domains are read from the recorded email addresses.")
        show_table(domains.value_counts().head(10).rename_axis("Sender domain").reset_index(name="Messages"))
        return

    st.text(coverage.source)
    if coverage.source == ENRON_DIRECTORY_SOURCE:
        st.link_button("Read the public source", ENRON_DIRECTORY_URL)
    matched_recipients = int(coverage.recipient_counts["Recipient links"].sum())
    matched_senders = int(coverage.sender_departments.notna().sum())
    st.caption(
        f"Sender department matched for {matched_senders:,} of {result.total_emails:,} messages. "
        f"Recipient department matched for {matched_recipients:,} of {coverage.total_links:,} To links. "
        f"Both departments matched for {coverage.matched_links:,} of {coverage.total_links:,} To links."
    )
    if matched_senders:
        show_table(coverage.sender_counts)
    if matched_recipients:
        show_table(coverage.recipient_counts)
    if coverage.matched_links:
        show_table(coverage.link_counts)
    if not matched_senders and not matched_recipients:
        st.info("The directory has no matching addresses within this archive's dates.")


def show_anomalies(evaluation):
    st.header("Behavioral outliers")
    st.caption("A flag marks an unusual message pattern for review. The archive has no confirmed anomaly labels for this evaluation.")
    show_table(evaluation.partitions)
    st.caption(f"{evaluation.overlap_rows:,} earlier messages excluded to avoid thread or content overlap.")
    if not evaluation.metrics:
        st.info(evaluation.status)
        return
    metrics = pd.DataFrame([
        {
            "Model": name,
            "Calibration alert rate": f"{metrics['calibration_alert_rate']:.2%}",
            "Test alert rate": f"{metrics['test_alert_rate']:.2%}",
            "Test alerts": metrics["test_alerts"],
        }
        for name, metrics in evaluation.metrics.items()
    ])
    st.subheader("Chronological holdout")
    st.caption(
        f"Calibration target {TARGET_ALERT_RATE:.0%}. The test alert rate measures review volume. "
        "Precision and recall require independently verified labels."
    )
    show_table(metrics)
    selected_model = st.selectbox("Show alerts from", list(evaluation.metrics))
    alerts = evaluation.alerts.loc[evaluation.alerts["model"].eq(selected_model)].drop(columns="model")
    if alerts.empty:
        st.info("This model raised no alerts in the test period.")
        return
    show_table(alerts)
    st.download_button("Download alerts as CSV", export_csv(alerts), "anomaly-alerts.csv", mime="text/csv")


with st.sidebar:
    st.title("Hidden Connections")
    page = st.radio("Navigate", PAGES, label_visibility="collapsed")
    st.divider()
    if st.button("Load public Enron sample", width="stretch"):
        try:
            analyze()
        except (OSError, ValueError) as exc:
            st.error(str(exc))
    with st.expander("Import a real archive"):
        with st.form("archive-import"):
            upload = st.file_uploader(
                "Email export", type=[suffix[1:] for suffix in sorted(SUPPORTED_FORMATS)],
                key=f"archive-file-{st.session_state.get('import_version', 0)}",
                help=f"Up to {MAX_ARCHIVE_ROWS:,} rows. CSV, Parquet, or a JSON array.",
            )
            source = st.text_input("Archive source", placeholder="Source or collection name", key="archive-source")
            verified_source = st.checkbox("I verified the archive contains real email records", key="archive-verified")
            submitted = st.form_submit_button("Analyze archive", type="primary")
        if submitted:
            if upload is None or not source.strip() or not verified_source:
                st.error("Choose a file and confirm its provenance before importing.")
            else:
                try:
                    raw = read_archive(upload, upload.name)
                    analyze(raw, source.strip())
                except (OSError, ValueError, TypeError) as exc:
                    st.error(str(exc))
    if "analysis" in st.session_state and st.button("Clear current analysis", width="stretch"):
        del st.session_state["analysis"]
        del st.session_state["source"]
        st.session_state["import_version"] = st.session_state.get("import_version", 0) + 1
        st.rerun()

st.title("Hidden Connections")
if "analysis" not in st.session_state:
    if "opened" not in st.session_state:
        st.session_state["opened"] = True
        try:
            analyze()
        except (OSError, ValueError) as exc:
            st.error(str(exc))
    if "analysis" not in st.session_state:
        st.info("Load the Enron sample or import a real archive to begin.")
        st.stop()

st.session_state["opened"] = True
result = st.session_state["analysis"]
df = result.df
st.text(st.session_state["source"])
st.caption(f"{df['date'].min():%d %b %Y} to {df['date'].max():%d %b %Y} · UTC")

if page == "Overview":
    show_overview(result)
elif page == "People & Network":
    graph = result.graph_engine
    st.header("Communication network")
    st.caption(f"Showing {len(graph.G)} contacts with the highest message activity.")
    st.plotly_chart(graph.create_plotly_figure(), width="stretch")
    first, second = st.columns(2)
    with first:
        st.subheader("Message activity")
        show_table(pd.DataFrame(graph.top_communicators))
    with second:
        st.subheader("Most active pairs")
        show_table(pd.DataFrame(graph.top_pairs))
    st.subheader("Indirect connections")
    st.caption(result.hidden_engine.key_insight)
    if result.hidden_engine.insights:
        show_table(pd.DataFrame(result.hidden_engine.insights))
    show_departments(result)
elif page == "Topics":
    st.header("Topics")
    if result.topic_engine.topic_summary:
        show_table(pd.DataFrame(result.topic_engine.topic_summary))
        st.line_chart(result.topic_engine.get_topic_timeline(df), y_label="Messages")
    else:
        st.info("There is insufficient recurring text to estimate topics.")
elif page == "Related Emails":
    st.header("Related emails")
    query = st.text_input("Search by subject or words from the message", key="related-query")
    if query.strip():
        matches = pd.DataFrame(result.embedding_engine.search_by_query(query, top_k=15))
        if matches.empty:
            st.info("No messages match your query.")
        else:
            show_table(matches[["subject", "from", "to", "similarity", "topic"]])
elif page == "Anomalies":
    show_anomalies(result.anomaly_engine.evaluation)
elif page == "Archive":
    st.header("Email archive")
    query = st.text_input("Filter by subject or sender").strip()
    match = (
        df["subject"].str.contains(query, case=False, regex=False)
        | df["from"].str.contains(query, case=False, regex=False)
    )
    rows = df.loc[match].sort_values("date", ascending=False)
    st.caption(f"{len(rows):,} matching messages")
    if not rows.empty:
        page_size = 100
        last_page = (len(rows) - 1) // page_size + 1
        number = st.number_input("Page", min_value=1, max_value=last_page, step=1,
                                 key=f"archive-page-{last_page}")
        start = (number - 1) * page_size
        visible = rows.iloc[start:start + page_size]
        columns = ["date", "from", "to", "subject", "topic"]
        if result.departments is not None:
            columns.append("sender_department")
        display = visible[columns]
        show_table(display)
        with st.expander("Read a message on this page"):
            selection = st.selectbox(
                "Message", visible.index, index=None,
                format_func=lambda index: f"{df.at[index, 'date']:%Y-%m-%d} · {df.at[index, 'subject']}",
            )
            if selection is not None:
                st.text(df.at[selection, "body"])
        st.download_button("Download matching headers", export_csv(rows[display.columns]),
                           "email-headers.csv", mime="text/csv")
else:
    st.header("Analysis stages")
    show_table(pd.DataFrame(result.stage_timings.items(), columns=["Stage", "Elapsed seconds"]))
