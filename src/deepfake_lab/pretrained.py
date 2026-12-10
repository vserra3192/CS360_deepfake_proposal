"""Inference adapters for the official DeepfakeBench v1.0.1 checkpoints."""
from pathlib import Path

from .io import sha256

ASSETS = {
    "xception": {
        "filename": "xception_best.pth",
        "sha256": "dd61186f9ac8e99aae85982cae338b555dfaeef042f6b699e5a55cae3998ba47",
        "release": "v1.0.1",
    },
    "efficientnetb4": {
        "filename": "effnb4_best.pth",
        "sha256": "74cbd82d7be1bf5e6adec717824274a95b4509b02e1e78401608d32b3cbeaf0f",
        "release": "v1.0.1",
    },
    "landmarks": {
        "filename": "shape_predictor_81_face_landmarks.dat",
        "sha256": "8cae4375589dd915d9a0a881101bed1bbb4e9887e35e63b024388f1ca25ff869",
        "release": "v1.0.0",
    },
}


class DeepfakeBenchDetector:
    """Expects an already aligned face crop, possibly degraded by an experiment.

    CPU is the reproducible default. No fallback to random or ImageNet weights.
    """

    def __init__(self, architecture, checkpoint, device="cpu", expected_sha256=None, threads=4):
        import torch
        from .vendor.deepfakebench.xception import Xception
        from .vendor.deepfakebench.efficientnetb4 import EfficientNetB4

        if architecture not in ("xception", "efficientnetb4"):
            raise ValueError("Supported architectures: xception, efficientnetb4")
        expected = expected_sha256 or ASSETS[architecture]["sha256"]
        if sha256(checkpoint) != expected:
            raise ValueError("Checkpoint SHA-256 mismatch: " + str(checkpoint))
        if threads < 1:
            raise ValueError("threads must be positive")
        torch.set_num_threads(threads)
        self.device = torch.device(device)
        config = dict(num_classes=2, inc=3, dropout=False, mode="original", pretrained=None)
        self.model = Xception(config) if architecture == "xception" else EfficientNetB4(config)
        state = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
        if not state or any(not key.startswith("backbone.") for key in state):
            raise ValueError("Unexpected checkpoint structure; expected DeepfakeBench backbone keys")
        state = {key.removeprefix("backbone."): value for key, value in state.items()}
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()

    def tensor(self, image):
        import cv2
        import numpy as np
        import torch
        # Matches DeepfakeBench load_rgb + ToTensor + mean/std 0.5.
        rgb = cv2.resize(np.asarray(image.convert("RGB")), (256, 256), interpolation=cv2.INTER_CUBIC)
        value = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().div(255)
        return value.sub(.5).div(.5).unsqueeze(0).to(self.device)

    def predict(self, image):
        import torch
        with torch.inference_mode():
            features = self.model.features(self.tensor(image))
            logits = self.model.classifier(features)
            if tuple(logits.shape) != (1, 2):
                raise ValueError("Expected two-class logits with shape [1, 2]")
            return float(torch.softmax(logits, dim=1)[0, 1].cpu())
