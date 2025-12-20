from __future__ import annotations

import subprocess
from pathlib import Path

from omegaconf import DictConfig


def ensure_data(cfg: DictConfig) -> None:
    raw_dir = Path(cfg.data.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    required = [
        cfg.data.train_transaction,
        cfg.data.train_identity,
        cfg.data.test_transaction,
        cfg.data.test_identity,
        cfg.data.sample_submission,
    ]

    missing = [name for name in required if not (raw_dir / name).exists()]
    if not missing:
        return

    try:
        subprocess.run(["dvc", "pull"], check=True)
    except Exception as exc:
        raise RuntimeError(
            f"Missing files in {raw_dir}: {missing}. "
            "Run `dvc pull` or place files into data/raw."
        ) from exc
