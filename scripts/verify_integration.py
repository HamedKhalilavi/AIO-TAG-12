"""Verify the bundled public archive and the main dashboard workflow."""

from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest


def main():
    app = Path(__file__).resolve().parents[1] / "app.py"
    test = AppTest.from_file(str(app), default_timeout=120).run()
    assert not test.exception, test.exception
    assert int(test.metric[0].value.replace(",", "")) > 0
    for page in ("People & Network", "Topics", "Related Emails", "Anomalies", "Archive", "Pipeline"):
        test.radio[0].set_value(page).run()
        assert not test.exception, (page, test.exception)
    test.radio[0].set_value("Related Emails").run()
    test.text_input(key="related-query").set_value("energy trading").run()
    assert not test.exception and test.dataframe, test.exception
    test.radio[0].set_value("People & Network").run()
    assert any("Recipient department matched for 18" in item.value for item in test.caption)
    directory = app.parent / "data" / "enron_departments.csv"
    test.file_uploader(key="department-file").set_value(("verified-directory.csv", directory.read_bytes(), "text/csv"))
    test.text_input(key="department-source").set_value("U.S. Senate hearing, May 15, 2002")
    attach = next(button for button in test.button if button.label == "Attach directory")
    attach.click().run()
    assert not test.exception and not test.error, (test.exception, test.error)
    assert any("Recipient department matched for 18" in item.value for item in test.caption)

    test.radio[0].set_value("Overview").run()
    archive = app.parent / "data" / "enron_sample_10k.csv"
    real_subset = pd.read_csv(archive, nrows=100).to_parquet()
    test.file_uploader[0].set_value(("enron-verified.parquet", real_subset, "application/octet-stream"))
    test.text_input(key="archive-source").set_value("Enron upload verification")
    test.checkbox(key="archive-verified").check()
    submit = next(button for button in test.button if button.label == "Analyze archive")
    submit.click().run()
    assert not test.exception and not test.error, (test.exception, test.error)
    assert 0 < int(test.metric[0].value.replace(",", "")) <= 100
    clear = next(button for button in test.button if button.label == "Clear current analysis")
    clear.click().run()
    assert not test.exception and not test.metric
    print("Default archive, seven views, email search, verified department and real Parquet uploads, and session reset verified.")


if __name__ == "__main__":
    main()
