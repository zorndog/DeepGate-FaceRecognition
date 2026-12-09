"""Online triplet mining strategies including Semi-Hard negative selection."""

from typing import Literal

import torch


def compute_pairwise_distances(embeddings: torch.Tensor, squared: bool = True) -> torch.Tensor:
    """Computes the (B, B) pairwise Euclidean distance matrix for embeddings.

    Args:
        embeddings: Tensor of shape ``(B, d)``.
        squared: If ``True``, returns squared Euclidean distances ``||u - v||^2``.
            If ``False``, returns Euclidean distances ``||u - v||``.

    Returns:
        Pairwise distance matrix of shape ``(B, B)`` with non-negative entries.

    Raises:
        ValueError: If ``embeddings`` is not a 2-D tensor.
    """
    if embeddings.ndim != 2:
        raise ValueError("expected embeddings with shape (B,d)")

    diff = embeddings.unsqueeze(1) - embeddings.unsqueeze(0)
    distances = diff.pow(2).sum(dim=-1)

    if not squared:
        distances = torch.sqrt(distances)

    return distances


def get_anchor_positive_and_negative_masks(
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Builds boolean masks for valid positive and negative pairs in a batch.

    Args:
        labels: 1-D tensor of shape ``(B,)`` containing integer identity class IDs.

    Returns:
        A tuple ``(pos_mask, neg_mask)`` of ``(B, B)`` boolean tensors:
            - ``pos_mask[i, j]`` is ``True`` iff ``labels[i] == labels[j]`` and ``i != j``.
            - ``neg_mask[i, j]`` is ``True`` iff ``labels[i] != labels[j]``.

    Raises:
        ValueError: If ``labels`` is not a 1-D tensor.

    Notes:
        - **Self-pair exclusion:** Every sample has distance ``0`` to itself, so the
          diagonal ``(i == j)`` must be masked out of ``pos_mask``; otherwise every anchor
          would trivially pair with itself as an effortless positive.
    """
    if labels.ndim != 1:
        raise ValueError("expected labels with shape (B,)")

    same_label = labels.unsqueeze(1) == labels.unsqueeze(0)
    diagonal = torch.eye(labels.size(0), dtype=torch.bool, device=labels.device)
    pos_mask = same_label & ~diagonal
    neg_mask = ~same_label

    return pos_mask, neg_mask


def mine_batch_hard_triplets(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chooses the farthest positive and nearest negative for each valid anchor."""
    if embeddings.ndim != 2 or labels.ndim != 1:
        raise ValueError("expected embeddings with shape (B, d) and labels with shape (B,)")
    if embeddings.size(0) != labels.size(0):
        raise ValueError("embeddings and labels must have the same batch size")

    positive_mask, negative_mask = get_anchor_positive_and_negative_masks(labels)
    distances = compute_pairwise_distances(embeddings.detach(), squared=True)
    anchor_indices: list[int] = []
    positive_indices: list[int] = []
    negative_indices: list[int] = []

    for anchor_idx in range(embeddings.size(0)):
        positive_candidates = torch.where(positive_mask[anchor_idx])[0]
        negative_candidates = torch.where(negative_mask[anchor_idx])[0]
        if positive_candidates.numel() == 0 or negative_candidates.numel() == 0:
            continue

        positive_idx = int(
            positive_candidates[torch.argmax(distances[anchor_idx, positive_candidates])].item()
        )
        negative_idx = int(
            negative_candidates[torch.argmin(distances[anchor_idx, negative_candidates])].item()
        )
        anchor_indices.append(anchor_idx)
        positive_indices.append(positive_idx)
        negative_indices.append(negative_idx)

    if not anchor_indices:
        empty = embeddings[:0]
        return empty, empty, empty

    return (
        embeddings[anchor_indices],
        embeddings[positive_indices],
        embeddings[negative_indices],
    )


def mine_semi_hard_triplets(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    margin: float = 0.2,
    fallback: Literal["hardest", "none"] = "hardest",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mines online semi-hard negative triplets from a mini-batch.

    Triplets ``(anchor, positive, negative)=(a,p,n)`` are mined by iterating over
    all ordered positive pairs ``(a,p)`` in the provided batch,
    and selecting the negative ``n`` to be the hardest (closest to ``a``)
    among those lying inside the semi-hard margin band:

        D(a, p) < D(a, n) < D(a, p) + margin

    where ``D(., .)`` is the squared Euclidean distance.

    Args:
        embeddings: L2-normalized embeddings of shape ``(B, d)``.
        labels: 1-D identity labels of shape ``(B,)``.
        margin: Margin threshold ``alpha > 0`` matching ``TripletMarginLoss.margin``.
        fallback: Strategy when no negative lies strictly inside the semi-hard band:
            - ``'hardest'``: Selects the closest negative ``argmin_n D(a, n)`` across all
              negatives in the batch so every ``(a, p)`` pair yields a triplet.
            - ``'none'``: Skips the ``(a, p)`` pair (strict FaceNet semi-hard mining).

    Returns:
        A tuple ``(anchors, positives, negatives)``, each of shape ``(M, d)``, where ``M``
        is the number of mined triplets. Returns ``(0, d)`` tensors if no valid triplets
        can be formed.

    Raises:
        ValueError: If ``margin <= 0``, ``fallback`` is invalid, or batch dimensions mismatch.

    Notes:
        - **Three regimes of negatives for an anchor-positive pair ``(a, p)``:**
          1. *Hard negatives* (``D(a, n) <= D(a, p)``): Closer to the anchor than the
             positive is. Produces large gradients, which can destabilize early training
             if driven by mislabeled or heavily occluded faces.
          2. *Semi-hard negatives* (``D(a, p) < D(a, n) < D(a, p) + margin``): Further
             than the positive, yet still violating the margin. Provides steady, informative
             gradients without collapse.
          3. *Easy negatives* (``D(a, n) >= D(a, p) + margin``): Already satisfy the margin
             and produce zero loss/gradient in ``TripletMarginLoss``.
        - **Why PK sampling matters:** A batch needs at least two samples per identity
          (``K >= 2``) and at least two distinct identities (``P >= 2``) so that both
          ``pos_mask`` and ``neg_mask`` are non-empty.
        - Using loops here is acceptable.
    """
    if embeddings.ndim != 2 or labels.ndim != 1:
        raise ValueError("expected embeddings with shape (B, d) and labels with shape (B,)")
    if embeddings.size(0) != labels.size(0):
        raise ValueError(
            f"batch sizes differ: embeddings={embeddings.size(0)}, labels={labels.size(0)}"
        )
    if margin <= 0:
        raise ValueError("margin must be greater than 0")
    if fallback not in ("hardest", "none"):
        raise ValueError("invalid fallback")

    positive_mask, negative_mask = get_anchor_positive_and_negative_masks(labels)
    distances = compute_pairwise_distances(embeddings.detach(), squared=True)

    # Convert once to Python lists: per-element ``.item()`` calls dominate the loop runtime.
    distance_rows: list[list[float]] = distances.cpu().tolist()
    positive_rows: list[list[bool]] = positive_mask.cpu().tolist()
    negative_rows: list[list[bool]] = negative_mask.cpu().tolist()
    batch_size = embeddings.size(0)

    anchor_indices: list[int] = []
    positive_indices: list[int] = []
    negative_indices: list[int] = []

    for anchor_idx in range(batch_size):
        anchor_distances = distance_rows[anchor_idx]
        all_negative_candidates = [
            (anchor_distances[negative_idx], negative_idx)
            for negative_idx in range(batch_size)
            if negative_rows[anchor_idx][negative_idx]
        ]
        for positive_idx in range(batch_size):
            if not positive_rows[anchor_idx][positive_idx]:
                continue

            positive_distance = anchor_distances[positive_idx]
            semi_hard_candidates = [
                (negative_distance, negative_idx)
                for negative_distance, negative_idx in all_negative_candidates
                if positive_distance < negative_distance < positive_distance + margin
            ]

            if semi_hard_candidates:
                chosen_idx = min(semi_hard_candidates)[1]
            elif fallback == "hardest" and all_negative_candidates:
                chosen_idx = min(all_negative_candidates)[1]
            else:
                continue

            anchor_indices.append(anchor_idx)
            positive_indices.append(positive_idx)
            negative_indices.append(chosen_idx)

    if not anchor_indices:
        empty = embeddings[:0]
        return empty, empty, empty

    return (
        embeddings[anchor_indices],
        embeddings[positive_indices],
        embeddings[negative_indices],
    )
