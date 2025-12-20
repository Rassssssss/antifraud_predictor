from __future__ import annotations

from pathlib import Path

import pandas as pd
from omegaconf import DictConfig


def load_ieee(cfg: DictConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_dir = Path(cfg.data.raw_dir)

    train_tr = pd.read_csv(raw_dir / cfg.data.train_transaction)
    train_id = pd.read_csv(raw_dir / cfg.data.train_identity)
    test_tr = pd.read_csv(raw_dir / cfg.data.test_transaction)
    test_id = pd.read_csv(raw_dir / cfg.data.test_identity)

    id_col = cfg.data.id_col

    train = train_tr.merge(train_id, on=id_col, how="left")
    test = test_tr.merge(test_id, on=id_col, how="left")

    return train, test
