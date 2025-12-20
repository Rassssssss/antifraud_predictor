from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from lightning import Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import MLFlowLogger
from omegaconf import DictConfig
from sklearn.utils.class_weight import compute_class_weight

from fraud_detection.data.io import load_ieee
from fraud_detection.features.preprocessing import build_transformer
from fraud_detection.models.lightning_module import FraudLightningModule, MLP
from fraud_detection.training.datamodule import DataSplits, FraudDataModule, make_splits
from fraud_detection.utils.git import get_commit_id


def train(cfg: DictConfig) -> None:
    train_df, _ = load_ieee(cfg)

    X_train_df, X_val_df, y_train, y_val = make_splits(
        train_df, cfg.data.target_col, cfg.train.val_size, cfg.seed
    )

    numeric_cols = [c for c in X_train_df.columns if X_train_df[c].dtype != "object"]
    categorical_cols = [c for c in X_train_df.columns if X_train_df[c].dtype == "object"]

    transformer = build_transformer(
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        max_categories=cfg.preprocess.max_categories,
        cat_unknown_value=cfg.preprocess.cat_unknown_value,
        num_imputer=cfg.preprocess.num_imputer,
        cat_imputer=cfg.preprocess.cat_imputer,
    )

    X_train = transformer.fit_transform(X_train_df)
    X_val = transformer.transform(X_val_df)

    if not hasattr(X_train, "toarray"):
        X_train_arr = np.asarray(X_train, dtype=np.float32)
        X_val_arr = np.asarray(X_val, dtype=np.float32)
    else:
        X_train_arr = X_train.toarray().astype(np.float32)
        X_val_arr = X_val.toarray().astype(np.float32)

    classes = np.array([0, 1])
    class_w = compute_class_weight("balanced", classes=classes, y=y_train.astype(int))
    pos_weight = float(class_w[1] / class_w[0])

    dm = FraudDataModule(
        splits=DataSplits(X_train_arr, y_train, X_val_arr, y_val),
        batch_size=cfg.train.batch_size,
        num_workers=cfg.train.num_workers,
    )
    dm.setup()

    model = MLP(in_dim=X_train_arr.shape[1], hidden_dims=list(cfg.model.hidden_dims), dropout=cfg.model.dropout)
    lit = FraudLightningModule(model=model, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay, pos_weight=pos_weight)

    commit_id = get_commit_id()
    mlflow_logger = MLFlowLogger(
        experiment_name=cfg.mlflow.experiment_name,
        tracking_uri=cfg.mlflow.tracking_uri,
    )
    mlflow_logger.log_hyperparams(
        {
            "seed": cfg.seed,
            "commit_id": commit_id,
            "batch_size": cfg.train.batch_size,
            "lr": cfg.train.lr,
            "weight_decay": cfg.train.weight_decay,
            "pos_weight": pos_weight,
        }
    )

    ckpt_dir = Path(cfg.artifacts_dir) / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    trainer = Trainer(
        max_epochs=cfg.train.max_epochs,
        logger=mlflow_logger,
        callbacks=[ModelCheckpoint(dirpath=str(ckpt_dir), monitor="val_loss", mode="min")],
        accelerator="auto",
        devices="auto",
        log_every_n_steps=20,
    )

    trainer.fit(lit, datamodule=dm)

    preprocess_path = Path(cfg.artifacts_dir) / "preprocess.joblib"
    joblib.dump({"transformer": transformer, "numeric_cols": numeric_cols, "categorical_cols": categorical_cols}, preprocess_path)
    mlflow_logger.experiment.log_artifact(mlflow_logger.run_id, str(preprocess_path))
