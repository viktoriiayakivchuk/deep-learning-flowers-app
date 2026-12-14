import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2

from src.transforms import CLASSES


class ConvBlock(nn.Module):
    """Standard convolutional block: Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CustomFlowerCNN(nn.Module):
    """Lightweight 4-block custom CNN trained from scratch as our baseline model.

    Input shape: (B, 3, 224, 224)
    Feature maps progression:
      - Block 1 (stride=2 + MaxPool): 224x224 -> 56x56 (32 ch)
      - Block 2 (MaxPool):             56x56  -> 28x28 (64 ch)
      - Block 3 (MaxPool):             28x28  -> 14x14 (128 ch)
      - Block 4 (MaxPool):             14x14  ->  7x7  (256 ch)
      - AdaptiveAvgPool2d((1, 1)):      7x7   ->  1x1  (256 ch)
    """

    def __init__(self, num_classes: int = len(CLASSES), dropout: float = 0.35):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 32, stride=2),
            ConvBlock(32, 64),
            ConvBlock(64, 128),
            ConvBlock(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=round(dropout * 0.7, 2)),
            nn.Linear(128, num_classes),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def build_custom_cnn(num_classes: int = len(CLASSES), dropout: float = 0.35) -> CustomFlowerCNN:
    """Factory function for the baseline CustomFlowerCNN model."""
    return CustomFlowerCNN(num_classes=num_classes, dropout=dropout)


def build_pretrained_model(
    num_classes: int = len(CLASSES),
    pretrained: bool = True,
) -> nn.Module:
    """Factory function for MobileNetV2 transfer learning model."""

    weights = "DEFAULT" if pretrained else None
    model = mobilenet_v2(weights=weights)

    # Freeze the feature extractor for initial training
    for param in model.features.parameters():
        param.requires_grad = False

    # Replace the classifier for flower classification
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)

    return model