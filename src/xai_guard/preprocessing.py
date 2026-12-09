from PIL import Image, ImageOps
from torchvision import transforms
import numpy as np
from io import BytesIO
from pathlib import Path

from xai_guard.config import (
    IMAGE_SIZE,
    MEAN,
    STD,
    DEVICE
)


def decode_image(image) -> Image.Image:

    # Already a PIL image
    if isinstance(image, Image.Image):
        return image.convert("RGB")

    # Hugging Face image dictionary
    if isinstance(image, dict):

        if image.get("bytes") is not None:
            return Image.open(
                BytesIO(image["bytes"])
            ).convert("RGB")

        if image.get("path") is not None:
            return Image.open(
                image["path"]
            ).convert("RGB")

        raise ValueError("Image dictionary contains no bytes or path.")

    # NumPy array
    if isinstance(image, np.ndarray):
        return Image.fromarray(image).convert("RGB")

    # Raw image bytes
    if isinstance(image, bytes):
        return Image.open(
            BytesIO(image)
        ).convert("RGB")

    # Local image path
    if isinstance(image, (str, Path)):
        return Image.open(image).convert("RGB")

    raise TypeError(
        f"Unsupported image type: {type(image)}"
    )

normalize_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=MEAN,
        std=STD
    )
])


def prepare_image(image: Image.Image) -> Image.Image:

    image = image.convert("RGB")

    image = ImageOps.pad(
        image,
        (IMAGE_SIZE, IMAGE_SIZE),
        method=Image.Resampling.BILINEAR,
        color=(0, 0, 0)
    )

    return image


def image_to_tensor(image: Image.Image, device=DEVICE):

    image = prepare_image(image)

    tensor = normalize_transform(image)

    return tensor.unsqueeze(0).to(device)