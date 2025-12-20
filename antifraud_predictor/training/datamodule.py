from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import torch
from lightning import LightningDataModule
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class DataSplits:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray


class FraudDataModule(LightningDataModule):
    def __init__(self, splits: DataSplits, batch_size: int, num_workers: int):
        super().__init__()
        self.splits = splits
        self.batch_size = batch_size
        self.num_workers = num_workers

    def setup(self, stage: Optional[str] = None):
        Xtr = torch.from_numpy(self.splits.X_train).float()
        ytr = torch.from_numpy(self.splits.y_train).float()
        Xva = torch.from_numpy(self.splits.X_val).float()
        yva = torch.from_numpy(self.splits.y_val).float()

        self.ds_train = TensorDataset(Xtr, ytr)
        self.ds_val = TensorDataset(Xva, yva)

    def train_dataloader(self):
        return DataLoader(self.ds_train, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers)

    def val_dataloader(self):
        return DataLoader(self.ds_val, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers)


def make_splits(df: pd.DataFrame, target_col: str, val_size: float, seed: int):
    y = df[target_col].astype("float32").values
    X = df.drop(columns=[target_col])

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=val_size, random_state=seed, stratify=y
    )
    return X_train, X_val, y_train, y_val
