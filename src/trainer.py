import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.losses import TripletMarginLoss
from src.metrics import evaluate_verification, generate_evaluation_pairs
from src.mining import mine_batch_hard_triplets, mine_semi_hard_triplets
from src.models import FaceEmbeddingNet

VAL_PAIRS = 10_000


@dataclass
class EpochStats:
    """Training and validation metrics for one epoch."""

    train_loss: float
    active_triplets_ratio: float
    val_accuracy: float
    val_auc: float
    val_eer: float
    val_margin: float
    epoch: int = 0
    is_best: bool = False


def load_history(path: Path) -> list[EpochStats]:
    """Load the epoch history.

    Args:
        path: Path to the .json file.

    Returns:
        List of EpochStats, one per epoch.
    """
    content = json.loads(Path(path).with_suffix(".json").read_text())
    return [EpochStats(**stats) for stats in content["history"]]


class MetricTrainer:
    """Train embeddings with semi-hard or batch-hard triplet mining."""

    def __init__(
        self,
        model: FaceEmbeddingNet,
        device: torch.device,
        mining_strategy: Literal["semi_hard", "batch_hard"] = "semi_hard",
        margin: float = 0.2,
        fallback: Literal["hardest", "none"] = "hardest",
        backbone_lr: float = 1e-5,
        projection_lr: float = 1e-4,
        checkpoint_dir: Path = Path("checkpoints"),
        seed: int = 42,
    ) -> None:
        """Create the trainer.

        Args:
            model: Embedding network to train.
            device: Device used for training and evaluation.
            mining_strategy: 'semi_hard' or 'batch_hard'.
            margin: Triplet margin alpha, used by the miner and the loss.
            fallback: Fallback.
            backbone_lr: Starting learning rate of the backbone.
            projection_lr: Starting learning rate of the projection head.
            checkpoint_dir: Directory for the default checkpoint path.
            seed: Seed of the validation pair sampling.
        """
        if margin <= 0:
            raise ValueError("margin must be greater than 0")
        if mining_strategy not in ("semi_hard", "batch_hard"):
            raise ValueError(f"Unknown mining strategy: {mining_strategy}")
        if fallback not in ("hardest", "none"):
            raise ValueError(f"Unknown semi-hard fallback: {fallback}")

        self.model = model.to(device)
        self.device = device
        self.mining_strategy = mining_strategy
        self.margin = margin
        self.fallback = fallback
        self.backbone_lr = backbone_lr
        self.projection_lr = projection_lr
        self.checkpoint_dir = checkpoint_dir
        self.seed = seed
        self.backbone_frozen = not any(p.requires_grad for p in model.backbone.parameters())

        self.loss_function = TripletMarginLoss(margin=margin, reduction="none")
        self.optimizer = torch.optim.AdamW(
            [
                {"params": model.backbone.parameters(), "lr": backbone_lr},
                {"params": model.projection_head.parameters(), "lr": projection_lr},
            ]
        )

    @torch.no_grad()
    def _get_embeddings(self, loader: DataLoader[Any]) -> tuple[torch.Tensor, torch.Tensor]:
        self.model.eval()
        embeddings = []
        labels = []
        for images, batch_labels in loader:
            embeddings.append(self.model(images.to(self.device)).cpu())
            labels.append(batch_labels)
        return torch.cat(embeddings), torch.cat(labels)

    def _mine(
        self, embeddings: torch.Tensor, labels: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.mining_strategy == "semi_hard":
            return mine_semi_hard_triplets(
                embeddings, labels, margin=self.margin, fallback=self.fallback
            )
        return mine_batch_hard_triplets(embeddings, labels)

    def fit(
        self,
        train_loader: DataLoader[Any],
        val_loader: DataLoader[Any],
        epochs: int,
        checkpoint_path: Path | None = None,
    ) -> list[EpochStats]:
        """Train epochs and keep the weights with the best validation AUC.

        Args:
            train_loader: Loader yielding PK batches (images, labels).
            val_loader: Loader over the validation identities.
            epochs: Number of epochs.
            checkpoint_path: Checkpoint path.

        Returns:
            One EpochStats per epoch.
        """
        if epochs <= 0:
            raise ValueError("epochs must be greater than 0")

        if checkpoint_path is None:
            margin_name = f"{self.margin:g}".replace(".", "p")
            checkpoint_path = self.checkpoint_dir / (
                f"best_{self.mining_strategy}_margin_{margin_name}.pt"
            )
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=epochs)
        history: list[EpochStats] = []
        best_auc = 0.0

        for epoch in range(1, epochs + 1):
            start_time = time.time()
            backbone_lr = self.optimizer.param_groups[0]["lr"]

            self.model.train()
            if self.backbone_frozen:
                self.model.backbone.eval()

            losses = []
            active_triplets = 0
            total_triplets = 0
            for images, labels in train_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                self.optimizer.zero_grad()
                embeddings = self.model(images)

                anchors, positives, negatives = self._mine(embeddings, labels)
                triplet_losses = self.loss_function(anchors, positives, negatives)
                if len(triplet_losses) == 0:
                    losses.append(0.0)
                    continue

                loss = triplet_losses.mean()
                loss.backward()
                self.optimizer.step()

                losses.append(loss.item())
                active_triplets += int((triplet_losses > 0).sum().item())
                total_triplets += len(triplet_losses)

            scheduler.step()

            val_embeddings, val_labels = self._get_embeddings(val_loader)
            distances, matches = generate_evaluation_pairs(
                val_embeddings, val_labels, num_pairs=VAL_PAIRS, seed=self.seed
            )
            metrics = evaluate_verification(distances, matches)

            is_best = metrics.auc > best_auc
            if is_best:
                best_auc = metrics.auc
                torch.save(self.model.state_dict(), checkpoint_path)

            stats = EpochStats(
                train_loss=float(np.mean(losses)),
                active_triplets_ratio=active_triplets / max(total_triplets, 1),
                val_accuracy=metrics.best_accuracy,
                val_auc=metrics.auc,
                val_eer=metrics.eer,
                val_margin=metrics.mean_neg_dist - metrics.mean_pos_dist,
                epoch=epoch,
                is_best=is_best,
            )
            history.append(stats)
            print(
                f"Epoch {epoch}/{epochs} | lr={backbone_lr:.1e} | loss={stats.train_loss:.4f} "
                f"| active={stats.active_triplets_ratio:.3f} | val AUC={stats.val_auc:.4f} "
                f"| val EER={stats.val_eer:.3f} | val margin={stats.val_margin:.3f} "
                f"| best={stats.is_best} | {time.time() - start_time:.0f}s"
            )

        self._save_history(checkpoint_path, epochs, history)
        state = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        return history

    def _save_history(
        self, checkpoint_path: Path, epochs: int, history: list[EpochStats]
    ) -> None:
        config = {
            "mining_strategy": self.mining_strategy,
            "fallback": self.fallback,
            "margin": self.margin,
            "backbone_lr": self.backbone_lr,
            "projection_lr": self.projection_lr,
            "backbone_frozen": self.backbone_frozen,
            "epochs": epochs,
            "embedding_dim": self.model.embedding_dim,
        }
        content = {"config": config, "history": [asdict(stats) for stats in history]}
        checkpoint_path.with_suffix(".json").write_text(json.dumps(content, indent=2))
