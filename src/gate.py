"""SmartGate: 1:N face enrollment, verification and threshold sweeps.

Stage 1 (enrollment): gallery images of authorized staff are embedded and stored together with
their identity names.

Stage 2 (verification): a probe image is embedded and compared with every gallery embedding
using the squared Euclidean distance. The gate opens when the smallest distance ``d_min`` is at
most the threshold ``tau``.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

DEFAULT_THRESHOLDS = np.linspace(0.05, 1.60, 312)


def infer_identity(path: str | Path) -> str:
    """Return the identity name encoded in an image filename."""
    stem = re.sub(r"_\d{4}$", "", Path(path).stem)

    parts = stem.split("_")
    half = len(parts) // 2
    if len(parts) % 2 == 0 and parts[:half] == parts[half:]:
        return "_".join(parts[:half])
    return stem


@dataclass
class GateDecision:
    """The gate decision for one probe image.

    Attributes:
        accepted: True if the gate opens.
        identity: The matched staff member if accepted, otherwise None.
        nearest_identity: The closest gallery identity.
        distance: Squared Euclidean distance to the closest gallery embedding.
    """

    accepted: bool
    identity: str | None
    nearest_identity: str
    distance: float


class SmartGate:
    """A 1:N face access gate built on a trained embedding model."""

    def __init__(
        self,
        model: torch.nn.Module,
        transform: Callable[[Image.Image], torch.Tensor],
        device: torch.device | str = "cpu",
    ) -> None:
        """Create the gate with an empty gallery.

        Args:
            model: Trained embedding network.
            transform: Evaluation transform turning an image into a tensor.
            device: Device used to compute embeddings.
        """
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.transform = transform

        self.gallery_embeddings: torch.Tensor | None = None
        self.gallery_labels: list[str] = []

    def embed_images(self, paths: list[Path], batch_size: int = 64) -> torch.Tensor:
        """Embed images and return L2-normalized embeddings of shape (N, d)."""
        embeddings = []
        for start in range(0, len(paths), batch_size):
            images = [
                Image.open(path).convert("RGB") for path in paths[start : start + batch_size]
            ]
            batch = torch.stack([self.transform(image) for image in images]).to(self.device)
            with torch.no_grad():
                embeddings.append(F.normalize(self.model(batch), dim=1).cpu())
        return torch.cat(embeddings)

    def enroll(self, embeddings: torch.Tensor, labels: list[str]) -> None:
        """Store gallery embeddings and their identity names."""
        if len(labels) == 0:
            raise ValueError("The gallery cannot be empty.")
        if len(labels) != len(embeddings):
            raise ValueError("Need exactly one label per gallery embedding.")

        self.gallery_embeddings = F.normalize(embeddings.cpu(), dim=1)
        self.gallery_labels = list(labels)

    def enroll_images(self, paths: list[Path], labels: list[str] | None = None) -> None:
        """Embed gallery images and enroll them."""
        if labels is None:
            labels = [infer_identity(path) for path in paths]
        self.enroll(self.embed_images(paths), labels)

    def search(self, probe_embeddings: torch.Tensor) -> tuple[list[str], np.ndarray]:
        """1:N search: find the closest gallery identity for every probe.

        Args:
            probe_embeddings: Probe embeddings of shape (N, d).
        """
        if self.gallery_embeddings is None:
            raise RuntimeError("Enroll the gallery first.")

        probes = F.normalize(probe_embeddings.cpu(), dim=1)
        differences = probes.unsqueeze(1) - self.gallery_embeddings.unsqueeze(0)
        distances = (differences**2).sum(dim=2)
        min_distances, nearest = distances.min(dim=1)
        nearest_labels = [self.gallery_labels[index] for index in nearest.tolist()]
        return nearest_labels, min_distances.numpy()

    def verify(self, probe_embedding: torch.Tensor, threshold: float) -> GateDecision:
        """Decide whether one probe embedding may pass."""
        if threshold < 0:
            raise ValueError("The threshold must be non-negative.")

        labels, distances = self.search(probe_embedding.reshape(1, -1))
        distance = float(distances[0])
        accepted = distance <= threshold
        return GateDecision(
            accepted=accepted,
            identity=labels[0] if accepted else None,
            nearest_identity=labels[0],
            distance=distance,
        )


@dataclass
class ThresholdSweep:
    """Gate metrics for every threshold in the sweep (all arrays share one shape)."""

    thresholds: np.ndarray
    tar: np.ndarray
    far: np.ndarray
    frr: np.ndarray
    balanced_accuracy: np.ndarray

    def best_balanced_index(self) -> int:
        """Return the index of the threshold with the highest balanced accuracy."""
        return int(np.argmax(self.balanced_accuracy))

    def high_security_index(self, max_far: float = 0.05) -> int | None:
        """Return the index with the highest TAR among thresholds with ``FAR <= max_far``."""
        allowed = np.flatnonzero(self.far <= max_far)
        if len(allowed) == 0:
            return None
        return int(allowed[np.argmax(self.tar[allowed])])


def sweep_thresholds(
    authorized_distances: np.ndarray,
    impostor_distances: np.ndarray,
    thresholds: np.ndarray = DEFAULT_THRESHOLDS,
) -> ThresholdSweep:
    """Compute TAR, FAR, FRR and balanced accuracy for every threshold.

    Args:
        authorized_distances: d_min of the authorized staff probes.
        impostor_distances: d_min of the impostor probes.
        thresholds: Candidate thresholds

    Returns:
        The metrics for each threshold,a probe is accepted when d_min <= tau
    """
    tar = np.array([np.mean(authorized_distances <= tau) for tau in thresholds])
    far = np.array([np.mean(impostor_distances <= tau) for tau in thresholds])
    frr = 1.0 - tar
    balanced_accuracy = (tar + (1.0 - far)) / 2.0
    return ThresholdSweep(thresholds, tar, far, frr, balanced_accuracy)
