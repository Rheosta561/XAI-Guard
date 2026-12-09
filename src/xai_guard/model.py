import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision import models

from xai_guard.config import (
    DEVICE,
    MODEL_CHECKPOINT
)


class ResNet50Classifier(nn.Module):

    def __init__(self):
        super().__init__()

        # Feature extraction backbone
        self.encoder = models.resnet50(weights=None)

        feature_dim = self.encoder.fc.in_features

        self.encoder.fc = nn.Identity()

        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(feature_dim, 2)
        )

        # Supervised contrastive projection head
        self.projector = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 128)
        )

    def forward(self, x, return_features=False):

        features = self.encoder(x)

        logits = self.classifier(features)

        if return_features:
            projections = self.projector(features)

            projections = F.normalize(
                projections,
                dim=1
            )

            return logits, projections

        return logits


def load_model(device=DEVICE):

    if not MODEL_CHECKPOINT.is_file():
        raise FileNotFoundError(MODEL_CHECKPOINT)

    model = ResNet50Classifier()

    checkpoint = torch.load(
        MODEL_CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model = model.to(device)

    model.eval()

    # Freeze model parameters
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    return model