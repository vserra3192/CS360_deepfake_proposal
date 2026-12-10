"""Align original frames once; then run paired edits on the fixed face crops."""
from collections import defaultdict
from pathlib import Path

from .io import load_manifest, sha256, write_csv, write_json
from .pretrained import ASSETS


def align(manifest, output, predictor_path):
    import cv2
    import dlib
    from .vendor.deepfakebench.alignment import extract_aligned_face_dlib

    if sha256(predictor_path) != ASSETS["landmarks"]["sha256"]:
        raise ValueError("Unexpected face-landmark predictor hash")
    samples = load_manifest(manifest)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(str(predictor_path))
    results, failures, bad_videos = [], [], set()
    for index, row in enumerate(samples):
        try:
            image = cv2.imread(row["path"])
            if image is None:
                raise ValueError("Unreadable input image")
            crop, _, _ = extract_aligned_face_dlib(detector, predictor, image)
            if crop is None:
                raise ValueError("No alignable face found")
            filename = f"face_{index:06d}.png"
            if not cv2.imwrite(str(output / filename), crop):
                raise ValueError("Could not save face crop")
            results.append(dict(row, path=filename, source_path=row["path"],
                                source_sha256=sha256(row["path"]), preprocessing="deepfakebench-aligned-256"))
        except Exception as exc:
            bad_videos.add(row["video_id"])
            failures.append(dict(sample_id=row["sample_id"], video_id=row["video_id"], error=str(exc)))
    # Keep complete videos only; record every exclusion even if some frames aligned.
    kept = [r for r in results if r["video_id"] not in bad_videos]
    fields = list(samples[0]) + ["source_path", "source_sha256", "preprocessing"]
    write_csv(output / "manifest.csv", kept, fields)
    write_csv(output / "alignment_failures.csv", failures, ["sample_id", "video_id", "error"])
    write_json(output / "alignment.json", {
        "source_manifest_sha256": sha256(manifest), "predictor_sha256": sha256(predictor_path),
        "input_frames": len(samples), "kept_frames": len(kept), "excluded_videos": sorted(bad_videos),
        "policy": "Largest dlib face; upstream 5-point alignment to 256px; edits AFTER alignment",
        "versions": {"dlib": dlib.__version__, "opencv": cv2.__version__},
    })
    if bad_videos:
        raise RuntimeError(f"Alignment excluded {len(bad_videos)} videos; review alignment_failures.csv and class balance before running")
    load_manifest(output / "manifest.csv")
    return output / "manifest.csv"
