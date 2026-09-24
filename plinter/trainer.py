"""Training loop: weighted BCE, OneCycle LR, mixed precision, early stopping on a composite score."""
import math

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from tqdm import tqdm

from plinter.metrics import composite_score, compute_metrics, format_metrics
from plinter.model import save_checkpoint


class EarlyStopping:
    """Stop when the monitored score (higher is better) has not improved for `patience` epochs."""

    def __init__(self, patience: int = 10, delta: float = 0.0):
        self.patience = patience
        self.delta = delta
        self.best_score = None
        self.counter = 0

    def step(self, score: float) -> bool:
        """Returns True if `score` is a new best."""
        if self.best_score is None or score > self.best_score + self.delta:
            self.best_score = score
            self.counter = 0
            return True
        self.counter += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.counter >= self.patience


class Trainer:
    def __init__(self, model: nn.Module, config: dict, device, steps_per_epoch: int):
        t = config["training"]
        self.model = model.to(device)
        self.config = config
        self.device = torch.device(device)
        self.epochs = t["epochs"]
        self.accum = t.get("grad_accum_steps", 1)

        params = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = AdamW(params, lr=t["lr"], weight_decay=t.get("weight_decay", 1e-4))
        self.scheduler = OneCycleLR(
            self.optimizer,
            max_lr=t["lr"],
            epochs=self.epochs,
            steps_per_epoch=math.ceil(steps_per_epoch / self.accum),
        )

        # Class imbalance: up-weight the positive (interacting) class in the loss
        pos_weight = torch.tensor([t["pos_weight"]], dtype=torch.float32, device=self.device)
        self.criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        use_amp = t.get("mixed_precision", False) and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def _to_device(self, batch):
        return [x.to(self.device, non_blocking=True) for x in batch]

    def train_epoch(self, loader) -> float:
        self.model.train()
        total_loss = 0.0
        self.optimizer.zero_grad(set_to_none=True)
        pbar = tqdm(loader, desc="Training", leave=False)
        for step, batch in enumerate(pbar):
            s_ids, s_mask, p_ids, p_mask, labels = self._to_device(batch)
            logits = self.model(s_ids, s_mask, p_ids, p_mask)
            loss = self.criterion(logits, labels.float()) / self.accum
            self.scaler.scale(loss).backward()

            if (step + 1) % self.accum == 0 or (step + 1) == len(loader):
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                self.scheduler.step()

            total_loss += loss.item() * self.accum
            pbar.set_postfix(loss=f"{total_loss / (step + 1):.4f}")
        return total_loss / len(loader)

    @torch.no_grad()
    def evaluate(self, loader):
        """Returns (mean loss, labels, logits)."""
        self.model.eval()
        total_loss, all_labels, all_logits = 0.0, [], []
        for batch in tqdm(loader, desc="Evaluating", leave=False):
            s_ids, s_mask, p_ids, p_mask, labels = self._to_device(batch)
            logits = self.model(s_ids, s_mask, p_ids, p_mask)
            total_loss += self.criterion(logits, labels.float()).item()
            all_labels.append(labels.cpu().numpy())
            all_logits.append(logits.cpu().numpy())
        return total_loss / len(loader), np.concatenate(all_labels), np.concatenate(all_logits)

    def fit(self, train_loader, val_loader, checkpoint_path) -> list[dict]:
        """Train with early stopping on the validation composite score.

        The best model is saved to `checkpoint_path`. Returns the per-epoch history.
        """
        t = self.config["training"]
        stopper = EarlyStopping(patience=t.get("patience", 10))
        history = []

        for epoch in range(1, self.epochs + 1):
            train_loss = self.train_epoch(train_loader)
            val_loss, labels, logits = self.evaluate(val_loader)
            metrics = compute_metrics(labels, logits)
            score = composite_score(metrics, t.get("early_stop_metric", "HM"), t.get("lambda_param", 0.5))

            improved = stopper.step(score)
            if improved:
                save_checkpoint(self.model, checkpoint_path, self.config)

            history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                            "val_score": score, **{f"val_{k}": v for k, v in metrics.items()}})
            print(f"Epoch {epoch}/{self.epochs} | train_loss {train_loss:.4f} | val_loss {val_loss:.4f} "
                  f"| score {score:.4f}{' *' if improved else ''}\n  {format_metrics(metrics)}")

            if stopper.should_stop:
                print(f"Early stopping after {epoch} epochs (best score {stopper.best_score:.4f}).")
                break

        return history
