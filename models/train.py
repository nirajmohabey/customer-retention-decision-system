"""Train baseline and primary classifiers; expose predict_proba."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


def train_logistic_regression(
    X: np.ndarray,
    y: np.ndarray,
    *,
    random_state: int,
    max_iter: int,
    class_weight: str | None,
):
    lr = LogisticRegression(
        max_iter=max_iter,
        random_state=random_state,
        class_weight=class_weight,
        solver="lbfgs",
    )
    lr.fit(X, y)
    return lr


def train_random_forest(
    X: np.ndarray,
    y: np.ndarray,
    *,
    random_state: int,
    n_estimators: int,
    max_depth: int,
    min_samples_leaf: int,
    class_weight: str | None,
    n_jobs: int,
):
    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
        class_weight=class_weight,
        n_jobs=n_jobs,
    )
    rf.fit(X, y)
    return rf


def positive_class_proba(model, X: np.ndarray) -> np.ndarray:
    proba = model.predict_proba(X)
    if proba.shape[1] < 2:
        return np.zeros(len(X))
    return proba[:, 1]
