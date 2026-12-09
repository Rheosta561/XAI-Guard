import torch
from io import BytesIO
from pathlib import Path
import numpy as np
from PIL import Image
from xai_guard.config import (
    DEVICE,
    THRESHOLD,
    CLASS_NAMES,
    TTA_ROTATIONS
)

from xai_guard.model import load_model
from xai_guard.preprocessing import image_to_tensor


class InferenceEngine:

    def __init__(self, device=DEVICE):

        self.device = device
        self.model = load_model(device)
        self.threshold = THRESHOLD


    @torch.inference_mode()
    def predict_batch(self, images, tta=True):

        images = images.to(self.device)

        if not tta:
            logits = self.model(images)
            return torch.softmax(
                logits.float(), dim=1
            )

        probabilities = []

        for k in TTA_ROTATIONS:

            rotated = torch.rot90(
                images,
                k=k,
                dims=(-2, -1)
            )

            logits = self.model(rotated)

            probs = torch.softmax(
                logits.float(),
                dim=1
            )

            probabilities.append(probs)

        return torch.stack(
            probabilities
        ).mean(dim=0)


    def predict_image(self, image, tta=True):

        tensor = image_to_tensor(image)

        probabilities = self.predict_batch(
            tensor,
            tta=tta
        )[0]

        probability_all = probabilities[1].item()
        probability_hem = probabilities[0].item()

        prediction = int(
            probability_all >= self.threshold
        )

        return {
            "prediction": prediction,
            "predicted_class": CLASS_NAMES[prediction],
            "probability_all": probability_all,
            "probability_hem": probability_hem,
            "threshold": self.threshold,
            "tta": tta
        }