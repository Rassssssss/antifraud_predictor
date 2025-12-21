from __future__ import annotations

from dataclasses import dataclass

import pytorch_lightning as pl
import torch
import torch.nn as nn
from torchmetrics.classification import AUROC, AveragePrecision, BinaryRecall


@dataclass
class MLPConfig:
    hidden_sizes: list[int]
    dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 1e-4


class MLP(nn.Module):
    def __init__(self, in_features: int, hidden_sizes: list[int], dropout: float):
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_features
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class FraudLightningModule(pl.LightningModule):
    def __init__(self, in_features: int, cfg: MLPConfig, pos_weight: float | None = None):
        super().__init__()
        self.save_hyperparameters(ignore=["pos_weight"])
        self.model = MLP(
            in_features=in_features, hidden_sizes=cfg.hidden_sizes, dropout=cfg.dropout
        )

        if pos_weight is None:
            self.loss_fn = nn.BCEWithLogitsLoss()
        else:
            w = torch.tensor([pos_weight], dtype=torch.float32)
            self.loss_fn = nn.BCEWithLogitsLoss(pos_weight=w)

        self.auroc = AUROC(task="binary")
        self.ap = AveragePrecision(task="binary")
        self.recall = BinaryRecall(threshold=0.5)

        self.lr = cfg.lr
        self.weight_decay = cfg.weight_decay

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def _shared_step(self, batch, stage: str) -> torch.Tensor:
        x, y = batch
        logits = self(x)
        loss = self.loss_fn(logits, y)

        probs = torch.sigmoid(logits)

        self.log(f"{stage}/loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        self.log(
            f"{stage}/auroc",
            self.auroc(probs, y.int()),
            prog_bar=False,
            on_step=False,
            on_epoch=True,
        )
        self.log(
            f"{stage}/pr_auc", self.ap(probs, y.int()), prog_bar=False, on_step=False, on_epoch=True
        )
        self.log(
            f"{stage}/recall@0.5",
            self.recall(probs, y.int()),
            prog_bar=False,
            on_step=False,
            on_epoch=True,
        )

        return loss

    def training_step(self, batch, batch_idx: int) -> torch.Tensor:
        return self._shared_step(batch, "train")

    def validation_step(self, batch, batch_idx: int) -> torch.Tensor:
        self._shared_step(batch, "val")

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
