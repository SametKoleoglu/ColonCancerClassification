from io import BytesIO
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn as nn
from PIL import Image

from src.data import create_transforms
from src.model import create_model


def load_model_from_checkpoint(
    checkpoint_path: str,
    device: torch.device,
) -> Tuple[nn.Module, List[str], int]:
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint bulunamadi: {path}")
    checkpoint = torch.load(path, map_location=device)
    class_names = checkpoint.get("class_names", [])
    image_size = checkpoint.get("image_size", 224)
    if class_names:
        num_classes = len(class_names)
    else:
        num_classes = checkpoint["model_state_dict"]["fc.weight"].shape[0]
    model = create_model(num_classes=num_classes, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, class_names, image_size


def prepare_image_tensor(image: Image.Image, image_size: int, device: torch.device) -> torch.Tensor:
    _, eval_transform, _ = create_transforms(image_size)
    tensor = eval_transform(image).unsqueeze(0)
    return tensor.to(device)


def predict_image(
    model: nn.Module,
    image_bytes: bytes,
    class_names: List[str],
    image_size: int,
    device: torch.device,
) -> Tuple[str, List[Tuple[str, float]]]:
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    input_tensor = prepare_image_tensor(image, image_size, device)
    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)[0]
    topk_probs, topk_indices = torch.topk(probs, k=min(len(class_names), 5))
    topk = []
    for prob, idx in zip(topk_probs.tolist(), topk_indices.tolist()):
        label = class_names[idx] if class_names else str(idx)
        topk.append((label, prob))
    predicted_label = topk[0][0]
    return predicted_label, topk
