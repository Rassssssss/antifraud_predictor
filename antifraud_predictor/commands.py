from __future__ import annotations

from pathlib import Path

import hydra
from omegaconf import DictConfig

from fraud_detection.data.dvc_utils import ensure_data
from fraud_detection.training.train import train as train_fn
from fraud_detection.inference.predict import predict as predict_fn


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    Path(cfg.artifacts_dir).mkdir(parents=True, exist_ok=True)

    cmd = cfg.get("command", None)
    if cmd is None:
        raise ValueError("Set command=train|predict via hydra: command=train")

    if cmd in {"train", "predict"}:
        ensure_data(cfg)

    if cmd == "train":
        train_fn(cfg)
        return

    if cmd == "predict":
        predict_fn(cfg)
        return

    raise ValueError(f"Unknown command: {cmd}")


if __name__ == "__main__":
    main()
