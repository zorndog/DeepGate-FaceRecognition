"""Embedding models for face recognition and deep metric learning."""

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class FaceEmbeddingNet(nn.Module):
    """Backbone neural network with projection head for hypersphere metric embeddings.

    Adapts a vision backbone (e.g. ResNet, MobileNet) to output an L2-normalized
    d-dimensional feature vector on the unit hypersphere.

    Attributes:
        backbone_name: Name of the convolutional architecture.
        embedding_dim: Dimensionality of the target metric space (d).
        backbone: The feature extraction network.
        projection_head: Linear layer mapping backbone features to embedding_dim.

    Note:
        The models backbone can be taken from torchvision,
        The following code can be used as example for resnet18.

        ```python
        import torchvision.models as models
        weights = models.ResNet18_Weights.DEFAULT
        model = models.resnet18(weights=weights)
        ```
    """

    def __init__(
        self,
        backbone: Literal["resnet18", "mobilenet_v3_small"] = "resnet18",
        embedding_dim: int = 128,
        pretrained: bool = True,
        freeze_backbone: bool = False,
    ) -> None:
        """Initializes FaceEmbeddingNet.

        Args:
            backbone: Choice of vision backbone ('resnet18' or 'mobilenet_v3_small').
            embedding_dim: Dimension of the output embedding vector.
            pretrained: If True, initializes with ImageNet pre-trained weights.
            freeze_backbone: If True, freezes backbone layers and trains only the head.
        """
        super().__init__()
        self.embedding_dim = embedding_dim
        if backbone == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            network = models.resnet18(weights=weights)
            feature_dim = network.fc.in_features
            network.fc = nn.Identity()

        elif backbone == "mobilenet_v3_small":
            weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            network = models.mobilenet_v3_small(weights=weights)
            feature_dim = network.classifier[-1].in_features
            network.classifier[-1] = nn.Identity()
        else:
            raise ValueError(f"Invalid backbone {backbone}")

        self.backbone = network
        self.projection_head = nn.Linear(feature_dim, embedding_dim)

        if freeze_backbone:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extracts and L2-normalizes face embeddings.

        Args:
            x: Input face images of shape (B, 3, H, W).

        Returns:
            L2-normalized embeddings of shape (B, embedding_dim).
        """
        features = self.backbone(x)
        embeddings = self.projection_head(features)
        return F.normalize(embeddings, p=2, dim=1)
