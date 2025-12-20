from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class PreprocessArtifacts:
    transformer: ColumnTransformer
    feature_names: list[str]


def build_transformer(
    numeric_cols: Iterable[str],
    categorical_cols: Iterable[str],
    max_categories: int,
    cat_unknown_value: str,
    num_imputer: str,
    cat_imputer: str,
):
    num_pipe = [
        ("imputer", SimpleImputer(strategy=num_imputer)),
        ("scaler", StandardScaler(with_mean=False)),
    ]
    cat_pipe = [
        ("imputer", SimpleImputer(strategy=cat_imputer, fill_value=cat_unknown_value)),
        (
            "ohe",
            OneHotEncoder(
                handle_unknown="ignore",
                max_categories=max_categories,
                sparse_output=True,
            ),
        ),
    ]

    return ColumnTransformer(
        transformers=[
            ("num", PipelineLike(num_pipe), list(numeric_cols)),
            ("cat", PipelineLike(cat_pipe), list(categorical_cols)),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )


class PipelineLike:
    def __init__(self, steps):
        self.steps = steps
        self._pipe = None

    def _ensure(self):
        if self._pipe is None:
            from sklearn.pipeline import Pipeline

            self._pipe = Pipeline(self.steps)

    def fit(self, X, y=None):
        self._ensure()
        return self._pipe.fit(X, y)

    def transform(self, X):
        self._ensure()
        return self._pipe.transform(X)

    def fit_transform(self, X, y=None):
        self._ensure()
        return self._pipe.fit_transform(X, y)
