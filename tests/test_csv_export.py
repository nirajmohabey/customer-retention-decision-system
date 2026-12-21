import csv

import pandas as pd

from pipeline.csv_export import write_report


def test_csv_protects_text_and_preserves_numeric_values(tmp_path):
    values = ["store_100", "-id", "+id", "=label", "@label", "\tlabel",
              " -id", "\nlabel", "\rlabel", "\ufefflabel", "\u00a0id"]
    frame = pd.DataFrame({"id": values, "amount": -1.5})
    path = tmp_path / "results.csv"
    write_report(frame, path)
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["id"] for row in rows] == [values[0], *("'" + item for item in values[1:])]
    assert all(row["amount"] == "-1.5" for row in rows)
    assert frame["id"].tolist() == values
