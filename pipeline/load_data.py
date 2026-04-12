"""Load raw Telco-style churn data; optional one-time download."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd


def ensure_raw_data(raw_path: Path, download_url: str | None) -> None:
    raw_path = Path(raw_path)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if raw_path.exists() and raw_path.stat().st_size > 0:
        return
    if not download_url:
        raise FileNotFoundError(
            f"Raw data not found at {raw_path}. Place Telco-Customer-Churn.csv there "
            "or set paths.raw_download_url in configs/default.yaml."
        )
    urllib.request.urlretrieve(download_url, raw_path)


def load_raw(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    if "Churn" not in df.columns:
        raise ValueError("Expected a 'Churn' column (Yes/No) in raw CSV.")
    return df
