"""Adapter contract: predict(PIL RGB image) -> scalar fake probability."""
import importlib
import numpy as np


class SyntheticDetector:
    """Texture heuristic for pipeline tests ONLY; not a deepfake detector."""

    def predict(self, image):
        gray = np.asarray(image.convert("L"), dtype=float) / 255
        if gray.shape[1] < 2:
            return 0.0
        return float(np.clip(np.abs(np.diff(gray, axis=1)).mean() * 3, 0, 1))


def load_detector(spec):
    if spec["adapter"] == "synthetic":
        return SyntheticDetector()
    module, name = spec["adapter"].split(":", 1)
    factory = getattr(importlib.import_module(module), name)
    detector = factory(**spec.get("kwargs", {}))
    if not callable(getattr(detector, "predict", None)):
        raise ValueError("Adapter must expose predict(image)")
    return detector
