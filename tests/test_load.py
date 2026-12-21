import hashlib
from io import BytesIO
from pathlib import Path

import pytest

from pipeline import load_data


def fixture(monkeypatch, *, label="Yes"):
    rows = [",".join(load_data.COLUMNS)]
    for i in range(2):
        row = {k: "No" for k in load_data.COLUMNS}
        row.update(customerID=f"000{i}-ABCDE", SeniorCitizen="0", tenure="1",
                   MonthlyCharges="5", TotalCharges=" ", Churn=label if i else "No")
        rows.append(",".join(row.values()))
    raw = "\n".join(rows).encode()
    monkeypatch.setattr(load_data, "SNAPSHOT", hashlib.sha256(raw).hexdigest())
    return raw


def test_cache_and_download_use_same_checks(tmp_path, monkeypatch):
    raw = fixture(monkeypatch)
    path = tmp_path / "sample.csv"
    response = BytesIO(raw)
    response.headers = {"Content-Length": str(len(raw))}
    monkeypatch.setattr(load_data.urllib.request, "urlopen", lambda url, timeout: response)
    df = load_data.ensure_raw_data(path, "fixture")
    assert len(df) == 2 and df.TotalCharges.isna().all()
    assert path.read_bytes() == raw
    path.write_bytes(raw + b"\n")
    with pytest.raises(ValueError, match="snapshot"):
        load_data.ensure_raw_data(path, "fixture")


@pytest.mark.parametrize("length", [0, 1, 999, load_data.MAX_BYTES + 1, None])
def test_incomplete_or_oversize_transfer_leaves_no_cache(tmp_path, monkeypatch, length):
    response = BytesIO(b"test")
    response.headers = {"Content-Length": str(length)} if length is not None else {}
    monkeypatch.setattr(load_data.urllib.request, "urlopen", lambda url, timeout: response)
    with pytest.raises(ValueError):
        load_data.ensure_raw_data(tmp_path / "test.csv", "fixture")
    assert not list(tmp_path.iterdir())


def test_target_schema_and_row_budget(tmp_path, monkeypatch):
    path = tmp_path / "test.csv"
    path.write_bytes(fixture(monkeypatch, label="unavailable"))
    with pytest.raises(ValueError, match="labels"):
        load_data.load_raw(path)
    path.write_bytes(fixture(monkeypatch))
    monkeypatch.setattr(load_data, "MAX_ROWS", 1)
    with pytest.raises(ValueError, match="budget"):
        load_data.load_raw(path)


def test_reviewed_snapshot():
    path = Path(__file__).resolve().parents[1] / "data/raw/Telco-Customer-Churn.csv"
    assert len(load_data.load_raw(path)) == 7043
