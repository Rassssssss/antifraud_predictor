from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PreprocessArtifacts:
    numeric_cols: list[str]
    categorical_cols: list[str]
    num_medians: dict[str, float]
    cat_mapping: dict[str, dict[str, int]]
    num_mean: dict[str, float]
    num_std: dict[str, float]


def _split_columns(df: pd.DataFrame, target: str, id_col: str) -> tuple[list[str], list[str]]:
    feature_cols = [c for c in df.columns if c not in {target, id_col}]
    categorical = [c for c in feature_cols if df[c].dtype == "object"]
    numeric = [c for c in feature_cols if c not in categorical]
    return numeric, categorical


def fit_preprocess(df: pd.DataFrame, target: str, id_col: str) -> PreprocessArtifacts:
    numeric_cols, categorical_cols = _split_columns(df, target=target, id_col=id_col)

    num_medians = {}
    for c in numeric_cols:
        num_medians[c] = float(pd.to_numeric(df[c], errors="coerce").median())

    cat_mapping: dict[str, dict[str, int]] = {}
    for c in categorical_cols:
        vals = df[c].fillna("__NA__").astype(str)
        uniq = pd.unique(vals)
        cat_mapping[c] = {v: i for i, v in enumerate(uniq)}

    num_mean, num_std = {}, {}
    for c in numeric_cols:
        x = pd.to_numeric(df[c], errors="coerce").fillna(num_medians[c]).astype(np.float32)
        m = float(x.mean())
        s = float(x.std()) if float(x.std()) > 1e-6 else 1.0
        num_mean[c] = m
        num_std[c] = s

    return PreprocessArtifacts(
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        num_medians=num_medians,
        cat_mapping=cat_mapping,
        num_mean=num_mean,
        num_std=num_std,
    )


def transform(
    df: pd.DataFrame, artifacts: PreprocessArtifacts, target: str, id_col: str
) -> tuple[np.ndarray, np.ndarray]:
    xs = []

    for c in artifacts.numeric_cols:
        x = (
            pd.to_numeric(df.get(c), errors="coerce")
            .fillna(artifacts.num_medians[c])
            .astype(np.float32)
        )
        x = (x - artifacts.num_mean[c]) / artifacts.num_std[c]
        xs.append(x.to_numpy().reshape(-1, 1))

    for c in artifacts.categorical_cols:
        mapping = artifacts.cat_mapping[c]
        x = (
            df.get(c)
            .fillna("__NA__")
            .astype(str)
            .map(lambda v, m=mapping: m.get(v, -1))
            .astype(np.int64)
        )
        xs.append(x.to_numpy().reshape(-1, 1).astype(np.float32))

    if not xs:
        X = np.zeros((len(df), 0), dtype=np.float32)
    else:
        X = np.concatenate(xs, axis=1).astype(np.float32)

    y = df[target].to_numpy().astype(np.float32)
    return X, y
