from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Dataset

from antifraud_predictor.features.preprocessing import (
    PreprocessArtifacts,
    fit_preprocess,
    transform,
)


class NumpyDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).float()

    def __len__(self) -> int:
        return self.y.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


@dataclass
class DataConfig:
    raw_dir: str
    train_transaction: str
    train_identity: str
    target: str = "isFraud"
    id_col: str = "TransactionID"


@dataclass
class TrainConfig:
    seed: int = 42
    val_size: float = 0.2
    batch_size: int = 512
    num_workers: int = 4
    pin_memory: bool = True


class IEEEFraudDataModule(pl.LightningDataModule):
    def __init__(self, data_cfg: DataConfig, train_cfg: TrainConfig):
        super().__init__()
        self.data_cfg = data_cfg
        self.train_cfg = train_cfg
        self.in_features: int | None = None
        self.pos_weight: float | None = None

        self.artifacts: PreprocessArtifacts | None = None
        self.train_ds: NumpyDataset | None = None
        self.val_ds: NumpyDataset | None = None

    def _read_train(self) -> pd.DataFrame:
        raw_dir = self.data_cfg.raw_dir
        tt = pd.read_csv(f"{raw_dir}/{self.data_cfg.train_transaction}")
        ti = pd.read_csv(f"{raw_dir}/{self.data_cfg.train_identity}")

        df = tt.merge(ti, on=self.data_cfg.id_col, how="left")
        return df

    @staticmethod
    def _stratified_split(
        y: np.ndarray, val_size: float, seed: int
    ) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        idx_pos = np.where(y == 1)[0]
        idx_neg = np.where(y == 0)[0]

        rng.shuffle(idx_pos)
        rng.shuffle(idx_neg)

        n_pos_val = int(len(idx_pos) * val_size)
        n_neg_val = int(len(idx_neg) * val_size)

        val_idx = np.concatenate([idx_pos[:n_pos_val], idx_neg[:n_neg_val]])
        train_idx = np.concatenate([idx_pos[n_pos_val:], idx_neg[n_neg_val:]])

        rng.shuffle(train_idx)
        rng.shuffle(val_idx)
        return train_idx, val_idx

    def setup(self, stage: str | None = None) -> None:
        pl.seed_everything(self.train_cfg.seed, workers=True)

        df = self._read_train()
        df[self.data_cfg.target] = df[self.data_cfg.target].astype(np.float32)

        y = df[self.data_cfg.target].to_numpy()
        train_idx, val_idx = self._stratified_split(y, self.train_cfg.val_size, self.train_cfg.seed)

        df_train = df.iloc[train_idx].reset_index(drop=True)
        df_val = df.iloc[val_idx].reset_index(drop=True)

        self.artifacts = fit_preprocess(
            df_train, target=self.data_cfg.target, id_col=self.data_cfg.id_col
        )
        X_train, y_train = transform(
            df_train, self.artifacts, target=self.data_cfg.target, id_col=self.data_cfg.id_col
        )
        X_val, y_val = transform(
            df_val, self.artifacts, target=self.data_cfg.target, id_col=self.data_cfg.id_col
        )

        self.train_ds = NumpyDataset(X_train, y_train)
        self.val_ds = NumpyDataset(X_val, y_val)
        self.in_features = int(X_train.shape[1])

        pos = float((y_train == 1).sum())
        neg = float((y_train == 0).sum())
        self.pos_weight = neg / max(pos, 1.0)

    def train_dataloader(self) -> DataLoader:
        assert self.train_ds is not None
        return DataLoader(
            self.train_ds,
            batch_size=self.train_cfg.batch_size,
            shuffle=True,
            num_workers=self.train_cfg.num_workers,
            pin_memory=self.train_cfg.pin_memory,
        )

    def val_dataloader(self) -> DataLoader:
        assert self.val_ds is not None
        return DataLoader(
            self.val_ds,
            batch_size=self.train_cfg.batch_size,
            shuffle=False,
            num_workers=self.train_cfg.num_workers,
            pin_memory=self.train_cfg.pin_memory,
        )
