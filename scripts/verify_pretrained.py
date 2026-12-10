"""Compare our preprocessing/adapter with pinned upstream network forward calls.

Usage: python scripts/verify_pretrained.py --source-dir path/to/DeepfakeBench --output runs/model-verification.json
The source checkout must match the revision in the vendor NOTICE.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image
from deepfake_lab.pretrained import ASSETS, DeepfakeBenchDetector
from deepfake_lab.transforms import transform
from deepfake_lab.io import sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--image", required=True, help="An already aligned face image")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    results = []
    for architecture, cls in (("xception", "Xception"), ("efficientnetb4", "EfficientNetB4")):
        source_path = Path(args.source_dir) / "training/networks" / f"{architecture}.py"
        source = source_path.read_text().replace("from metrics.registry import BACKBONE", "")
        source = "\n".join(line for line in source.splitlines() if not line.startswith("@BACKBONE."))
        namespace = {"__name__": "upstream_reference"}
        exec(compile(source, str(source_path), "exec"), namespace)
        reference = namespace[cls](dict(num_classes=2, inc=3, dropout=False, mode="original", pretrained=None))
        checkpoint = Path("weights/deepfakebench") / ASSETS[architecture]["filename"]
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        reference.load_state_dict({k.removeprefix("backbone."): v for k, v in state.items()}, strict=True)
        reference.eval()
        adapter = DeepfakeBenchDetector(architecture, checkpoint)
        with Image.open(args.image) as original:
            for condition in ("baseline", "jpeg_25", "resize_25"):
                image = transform(original, condition)
                # Independent implementation of upstream dataset image loading/normalization.
                rgb = cv2.resize(np.asarray(image), (256, 256), interpolation=cv2.INTER_CUBIC)
                tensor = torch.tensor(np.moveaxis(rgb, -1, 0).copy(), dtype=torch.float32) / 255
                tensor = ((tensor - .5) / .5).unsqueeze(0)
                with torch.inference_mode():
                    logits = reference(tensor)
                    if isinstance(logits, tuple):
                        logits = logits[0]
                    expected = float(logits.softmax(1)[0, 1])
                actual = adapter.predict(image)
                difference = abs(actual - expected)
                if difference > 1e-6:
                    raise AssertionError(f"{architecture}/{condition} diverged by {difference}")
                results.append(dict(architecture=architecture, condition=condition,
                                    upstream_probability=expected, adapter_probability=actual,
                                    absolute_difference=difference, source_sha256=sha256(source_path)))
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Passed {len(results)} upstream comparisons; max difference {max(r['absolute_difference'] for r in results)}")


if __name__ == "__main__":
    main()
