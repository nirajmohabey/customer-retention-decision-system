"""Stratified splits before any learning-based preprocessing."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split


def stratified_train_val_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    ids: pd.Series,
    *,
    test_size: float,
    val_size: float,
    random_state: int,
) -> dict:
    """
    First hold out test, then split remainder into train/val.
    val_size is fraction of (train+val) — e.g. 0.25 => 60/20/20 when test_size=0.2.
    """
    X_trv, X_test, y_trv, y_test, id_trv, id_test = train_test_split(
        X,
        y,
        ids,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    # val_size = fraction of the (train+val) pool held out for validation
    X_train, X_val, y_train, y_val, id_train, id_val = train_test_split(
        X_trv,
        y_trv,
        id_trv,
        test_size=val_size,
        stratify=y_trv,
        random_state=random_state,
    )
    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "id_train": id_train.reset_index(drop=True),
        "id_val": id_val.reset_index(drop=True),
        "id_test": id_test.reset_index(drop=True),
    }
