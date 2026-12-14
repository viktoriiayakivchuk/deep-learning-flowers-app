from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image

from src.models import build_custom_cnn, build_pretrained_model
from src.transforms import CLASSES, get_eval_transforms


def load_model(
    checkpoint_path: str | Path,
    model_name: str = "mobilenet_v2",
    device: torch.device | str | None = None,
) -> nn.Module:
    """Load a trained flower classification model."""

    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    if model_name == "custom_cnn":
        model = build_custom_cnn(
            num_classes=len(CLASSES)
        )

    elif model_name == "mobilenet_v2":
        model = build_pretrained_model(
            num_classes=len(CLASSES),
            pretrained=False,
        )

    else:
        raise ValueError(
            f"Unsupported model: {model_name}"
        )

    # Load checkpoint
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    # Support both checkpoint formats
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

    return model


@torch.inference_mode()
def predict_image(
    image: Image.Image,
    model: nn.Module,
    device: torch.device | str,
) -> dict:
    """Predict flower class and class probabilities."""

    transform = get_eval_transforms()

    image = image.convert("RGB")

    image_tensor = transform(image)
    image_tensor = image_tensor.unsqueeze(0).to(device)

    model.eval()

    logits = model(image_tensor)
    probabilities = torch.softmax(logits, dim=1)[0]

    predicted_idx = int(probabilities.argmax().item())

    return {
        "predicted_class": CLASSES[predicted_idx],
        "confidence": float(
            probabilities[predicted_idx].item()
        ),
        "probabilities": {
            cls: float(probabilities[idx].item())
            for idx, cls in enumerate(CLASSES)
        },
    }