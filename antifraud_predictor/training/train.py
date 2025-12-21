from __future__ import annotations

import hydra
import pytorch_lightning as pl
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.loggers import MLFlowLogger

from antifraud_predictor.data.dvc_utils import ensure_data
from antifraud_predictor.models.lightning_module import FraudLightningModule, MLPConfig
from antifraud_predictor.training.datamodule import DataConfig, IEEEFraudDataModule, TrainConfig
from antifraud_predictor.utils.git import get_git_commit_id


def _build_datamodule(cfg: DictConfig) -> IEEEFraudDataModule:
    data_cfg = DataConfig(**OmegaConf.to_container(cfg.data, resolve=True))
    train_cfg = TrainConfig(
        seed=int(cfg.train.seed),
        val_size=float(cfg.train.val_size),
        batch_size=int(cfg.train.batch_size),
        num_workers=int(cfg.train.num_workers),
        pin_memory=bool(cfg.train.pin_memory),
    )
    return IEEEFraudDataModule(data_cfg=data_cfg, train_cfg=train_cfg)


def _build_model(cfg: DictConfig, in_features: int, pos_weight: float) -> FraudLightningModule:
    model_cfg = MLPConfig(**OmegaConf.to_container(cfg.model, resolve=True))
    return FraudLightningModule(in_features=in_features, cfg=model_cfg, pos_weight=pos_weight)


def _build_logger(cfg: DictConfig) -> MLFlowLogger:
    return MLFlowLogger(
        experiment_name=str(cfg.mlflow.experiment_name),
        tracking_uri=str(cfg.mlflow.tracking_uri),
        run_name=(
            None if cfg.mlflow.get("run_name") in (None, "null") else str(cfg.mlflow.run_name)
        ),
    )


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    ensure_data(cfg)

    pl.seed_everything(int(cfg.train.seed), workers=True)

    dm = _build_datamodule(cfg)
    dm.setup()

    if dm.in_features is None or dm.pos_weight is None:
        raise RuntimeError(
            "DataModule did not set in_features/pos_weight. Check datamodule.setup()."
        )

    model = _build_model(cfg, in_features=int(dm.in_features), pos_weight=float(dm.pos_weight))
    logger = _build_logger(cfg)

    logger.log_hyperparams(
        {
            "git_commit": get_git_commit_id(),
            "in_features": int(dm.in_features),
            **OmegaConf.to_container(cfg.data, resolve=True),
            **OmegaConf.to_container(cfg.model, resolve=True),
            **OmegaConf.to_container(cfg.train, resolve=True),
        }
    )

    trainer = pl.Trainer(
        max_epochs=int(cfg.train.max_epochs),
        accelerator=str(cfg.train.accelerator),
        devices=int(cfg.train.devices),
        precision=int(cfg.train.precision),
        log_every_n_steps=int(cfg.train.log_every_n_steps),
        logger=logger,
        enable_checkpointing=False,
        enable_model_summary=False,
    )

    trainer.fit(model, dm)


if __name__ == "__main__":
    main()
