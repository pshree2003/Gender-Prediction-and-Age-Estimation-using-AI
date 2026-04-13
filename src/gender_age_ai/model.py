from __future__ import annotations

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class GenderAgeNet(nn.Module):
    def __init__(self, pretrained: bool = False, dropout: float = 0.3):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)
        features = backbone.fc.in_features
        backbone.fc = nn.Identity()

        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(features, 128),
            nn.ReLU(inplace=True),
        )
        self.gender_head = nn.Linear(128, 1)
        self.age_head = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(x)
        features = self.head(features)
        gender_logits = self.gender_head(features).squeeze(-1)
        age_prediction = self.age_head(features).squeeze(-1)
        return gender_logits, age_prediction
