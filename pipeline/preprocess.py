"""Preprocessing: fit ONLY on training data after split."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def forbidden_columns_present(df: pd.DataFrame, substrings: list[str]) -> list[str]:
    lower = {c.lower(): c for c in df.columns}
    hits: list[str] = []
    for sub in substrings:
        s = sub.lower()
        for lc, orig in lower.items():
            if s in lc and orig not in hits:
                hits.append(orig)
    return hits


def _separate_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    if "customerID" not in df.columns:
        raise ValueError("Expected 'customerID' column for traceable outputs.")
    ids = df["customerID"].astype(str)
    y = df["Churn"].map({"Yes": 1, "No": 0}).astype(np.int8)
    X = df.drop(columns=["customerID", "Churn"])
    return X, y, ids


def prepare_xy_ids(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Parse target; drop ID from feature matrix."""
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return _separate_features(df)


def build_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    numeric_features = X_train.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X_train.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, max_categories=50),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_features),
            ("cat", categorical_pipe, categorical_features),
        ],
        verbose_feature_names_out=False,
    )


def fit_transform_train(preprocessor: ColumnTransformer, X_train: pd.DataFrame) -> np.ndarray:
    return preprocessor.fit_transform(X_train)


def transform(preprocessor: ColumnTransformer, X: pd.DataFrame) -> np.ndarray:
    return preprocessor.transform(X)
