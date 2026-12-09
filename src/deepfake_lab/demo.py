"""Generate harmless deterministic textures to exercise all pipeline stages."""
from pathlib import Path
import numpy as np
from PIL import Image
from .io import FIELDS, write_csv


def create_demo(directory, seed=360):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    rows = []
    for split, count in (("validation", 4), ("test", 8)):
        for group in range(count):
            source = f"{split}_{group:02d}"
            for label in (0, 1):
                video = f"{source}_{label}"
                for frame in range(3):
                    sid = f"{video}_{frame:02d}"
                    y, x = np.mgrid[:64, :64]
                    texture = (x / 64 * 100 + 60 + rng.normal(0, 3, (64, 64)))
                    if label:
                        texture += ((x + y) % 2) * rng.uniform(40, 100)
                    rgb = np.repeat(np.clip(texture, 0, 255).astype('uint8')[:, :, None], 3, axis=2)
                    Image.fromarray(rgb).save(directory / f"{sid}.png")
                    rows.append(dict(sample_id=sid, video_id=video, source_group=source,
                                     path=f"{sid}.png", label=label, split=split, method="synthetic"))
    write_csv(directory / "manifest.csv", rows, FIELDS)
    return directory / "manifest.csv"
