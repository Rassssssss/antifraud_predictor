from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from fraud_detection.data.io import load_ieee
from omegaconf import DictConfig


def predict(cfg: DictConfig) -> None:
    _, test_df = load_ieee(cfg)

    preprocess_path = Path(cfg.artifacts_dir) / "preprocess.joblib"
    if not preprocess_path.exists():
        raise FileNotFoundError(f"Missing {preprocess_path}. Run training first.")

    pack = joblib.load(preprocess_path)
    transformer = pack["transformer"]

    id_col = cfg.data.id_col
    X_test_df = test_df.drop(columns=[cfg.data.target_col], errors="ignore")

    X_test = transformer.transform(X_test_df)
    if hasattr(X_test, "toarray"):
        X_test = X_test.toarray().astype(np.float32)
    else:
        X_test = np.asarray(X_test, dtype=np.float32)

    ckpt_dir = Path(cfg.artifacts_dir) / "checkpoints"
    ckpts = sorted(ckpt_dir.glob("*.ckpt"))
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints found in {ckpt_dir}")

    ckpt_path = ckpts[-1]

    from fraud_detection.models.lightning_module import MLP, FraudLightningModule

    dummy_model = MLP(
        in_dim=X_test.shape[1], hidden_dims=list(cfg.model.hidden_dims), dropout=cfg.model.dropout
    )
    lit = FraudLightningModule.load_from_checkpoint(str(ckpt_path), model=dummy_model)

    lit.eval()
    with torch.no_grad():
        probs = torch.sigmoid(lit(torch.from_numpy(X_test))).cpu().numpy()

    out = pd.DataFrame({id_col: test_df[id_col].values, cfg.data.target_col: probs})
    out_path = Path(cfg.artifacts_dir) / "predictions.csv"
    out.to_csv(out_path, index=False)
