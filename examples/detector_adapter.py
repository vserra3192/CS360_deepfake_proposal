"""Copy into an importable project_detectors package after selecting a checkpoint.

Use the checkpoint author's architecture, preprocessing, and output convention.
This deliberately fails until implemented; it must never generate random scores.
"""
from deepfake_lab.io import sha256


class Detector:
    def __init__(self, checkpoint, device="cpu", expected_sha256=None):
        self.checkpoint_sha256 = sha256(checkpoint)
        if expected_sha256 and self.checkpoint_sha256 != expected_sha256:
            raise ValueError("Checkpoint hash mismatch")
        raise NotImplementedError(
            "Load the verified deepfake-trained architecture/checkpoint here, "
            "switch to evaluation mode, and implement its documented preprocessing."
        )

    def predict(self, image):
        """Accept RGB PIL image; return float P(fake) in [0,1].

        Apply documented face handling, resize, color order and normalization.
        Use inference mode, sigmoid for a fake logit or softmax's verified fake
        class for two logits. Never assume a class index or output convention.
        """
        raise NotImplementedError
