"""Validate the checked-in Telco snapshot before training or installing a download."""
from __future__ import annotations

import csv
import hashlib
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import urllib.request

import numpy as np
import pandas as pd

# This Git blob and its Windows checkout differ only in line endings.
SNAPSHOT = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"
WINDOWS_SNAPSHOT = "88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a"
MAX_BYTES = 2 * 1024**2
MAX_ROWS = 10_000
COLUMNS = (
    "customerID gender SeniorCitizen Partner Dependents tenure PhoneService MultipleLines "
    "InternetService OnlineSecurity OnlineBackup DeviceProtection TechSupport StreamingTV "
    "StreamingMovies Contract PaperlessBilling PaymentMethod MonthlyCharges TotalCharges Churn"
).split()
NUMERIC = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]


def load_raw(csv_path: Path) -> pd.DataFrame:
    with Path(csv_path).open("rb") as source:
        raw = source.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES or hashlib.sha256(raw).hexdigest() not in {SNAPSHOT, WINDOWS_SNAPSHOT}:
        raise ValueError("Unexpected Telco snapshot. Restore the reviewed CSV before running.")
    reader = csv.reader(StringIO(raw.decode("utf-8"), newline=""), strict=True)
    if next(reader, None) != COLUMNS:
        raise ValueError("Unexpected Telco columns")
    rows = []
    for row in reader:
        if len(rows) >= MAX_ROWS or len(row) != len(COLUMNS) or any(len(v) > 128 for v in row):
            raise ValueError("Telco row or field budget exceeded")
        if any(not v.strip() for col, v in zip(COLUMNS, row) if col != "TotalCharges"):
            raise ValueError("Missing required Telco value")
        rows.append(row)

    df = pd.DataFrame(rows, columns=COLUMNS)
    if set(df.Churn) != {"Yes", "No"} or not df.customerID.is_unique or not df.customerID.str.fullmatch(
        r"[0-9]{4}-[A-Z]{5}"
    ).all():
        raise ValueError("Unexpected Telco labels or customer IDs")
    for name in NUMERIC:
        values = df[name].str.strip()
        if name == "TotalCharges":
            values = values.mask(values.eq(""))
        column = pd.to_numeric(values, errors="raise")
        if not np.isfinite(column.dropna()).all() or (column < 0).any():
            raise ValueError("Invalid Telco numeric value")
        df[name] = column
    if not df.SeniorCitizen.isin([0, 1]).all() or (df.tenure % 1 != 0).any():
        raise ValueError("Unexpected Telco indicator or tenure")
    categorical = df.drop(columns=[*NUMERIC, "customerID", "Churn"])
    width = len(NUMERIC) + sum(min(50, n) for n in categorical.nunique())
    # Allow for SMOTE growing the training set up to twice its original size.
    if 2 * len(df) * width * 8 > 32 * 1024**2:
        raise ValueError("Projected feature matrix exceeds budget")
    return df


def ensure_raw_data(raw_path: Path, download_url: str | None) -> pd.DataFrame:
    raw_path = Path(raw_path)
    if raw_path.exists():
        return load_raw(raw_path)
    if not download_url:
        raise FileNotFoundError("Restore the checked-in Telco snapshot.")
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=raw_path.parent) as temp:
        staged = Path(temp) / raw_path.name
        deadline = time.monotonic() + 60
        with urllib.request.urlopen(download_url, timeout=10) as response, staged.open("xb") as output:
            length = int(response.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BYTES:
                raise ValueError("Missing or excessive Telco content length")
            received = 0
            while chunk := response.read(min(65536, length - received + 1)):
                received += len(chunk)
                if received > length or time.monotonic() > deadline:
                    raise ValueError("Telco transfer budget exceeded")
                output.write(chunk)
            if received != length:
                raise ValueError("Incomplete Telco download")
        df = load_raw(staged)
        staged.replace(raw_path)
        return df
