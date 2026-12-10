"""Score every sample/condition, then analyze a matched complete-video cohort."""
import json
import math
import platform
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from PIL import Image

from .detectors import load_detector
from .io import load_manifest, read_csv, sha256, write_csv, write_json
from .metrics import aggregate_videos, bootstrap, choose_threshold, metrics, THRESHOLD_POLICIES
from .transforms import CONDITIONS, transform

SCORE_FIELDS = ["detector", "condition", "sample_id", "video_id", "source_group",
                "label", "split", "method", "score", "status", "error"]


def validate_config(config):
    if config.get("threshold_policy", "observed-v1") not in THRESHOLD_POLICIES:
        raise ValueError("Unknown threshold policy")
    detectors = config.get("detectors", [])
    names = [d["name"] for d in detectors]
    if not names or len(set(names)) != len(names):
        raise ValueError("Supply at least one uniquely named detector")
    conditions = config.get("conditions", list(CONDITIONS))
    if (not conditions or "baseline" not in conditions or
            len(set(conditions)) != len(conditions) or not set(conditions) <= set(CONDITIONS)):
        raise ValueError("Conditions must be unique supported conditions including baseline")
    if not isinstance(config.get("seed", 360), int):
        raise ValueError("seed must be an integer")
    iterations = config.get("bootstrap_iterations", 1000)
    if not isinstance(iterations, int) or iterations < 0:
        raise ValueError("bootstrap_iterations must be a nonnegative integer")
    for detector in detectors:
        if detector["adapter"] == "synthetic":
            if config.get("purpose") != "synthetic-smoke-test":
                raise ValueError("Synthetic adapter is only allowed in synthetic-smoke-test runs")
        elif not all(detector.get(k) for k in
                     ("checkpoint_sha256", "training_data", "preprocessing", "overlap_audit")):
            raise ValueError("Real detectors require provenance and overlap audit; see docs/models.md")
    return conditions


def run(manifest, config_path, output):
    config = json.loads(Path(config_path).read_text())
    config.setdefault("threshold_policy", "midpoint-v2")
    conditions = validate_config(config)
    samples = load_manifest(manifest)
    if config.get("cohort_commitment"):
        from .cohort import verify_cohort
        verify_cohort(samples, config["cohort_commitment"])
    if config.get("expected_frames_per_video"):
        from collections import Counter
        counts = Counter(r["video_id"] for r in samples)
        if set(counts.values()) != {config["expected_frames_per_video"]}:
            raise ValueError("Prepared cohort has unexpected frame counts")
    expected_preprocessing = config.get("input_preprocessing")
    if expected_preprocessing and any(r.get("preprocessing") != expected_preprocessing for r in samples):
        raise ValueError("Input manifest is missing the required face preprocessing; run the align command first")
    frozen = None
    if config.get("frozen_thresholds"):
        from .calibration import verify_frozen
        frozen = json.loads(Path(config["frozen_thresholds"]).read_text())
        verify_frozen(frozen, samples, config)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", config)
    if frozen is not None:
        write_json(output / "thresholds.frozen.json", frozen)
    write_csv(output / "manifest.resolved.csv", samples)
    try:
        git = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL,
                                      text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        git, dirty = None, True
    packages = {p: version(p) for p in ("numpy", "Pillow")}
    from importlib.metadata import PackageNotFoundError
    for package in ("torch", "efficientnet-pytorch", "opencv-python-headless", "scikit-image", "dlib"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            pass
    write_json(output / "provenance.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(), "git_commit": git,
        "git_dirty": dirty, "python": platform.python_version(), "platform": platform.platform(),
        "packages": packages,
        "manifest_sha256": sha256(manifest), "config_sha256": sha256(config_path),
        "input_sha256": {r["sample_id"]: sha256(r["path"]) if Path(r["path"]).is_file() else None
                         for r in samples},
        "code_sha256": {str(p.relative_to(Path(__file__).parent)): sha256(p)
                        for p in sorted(Path(__file__).parent.rglob("*.py"))},
        "purpose": config.get("purpose", "research"),
    })
    scores = []
    # Stream results so a later interruption retains completed inference records.
    import csv
    with (output / "scores.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SCORE_FIELDS)
        writer.writeheader()
        for spec in config["detectors"]:
            detector = load_detector(spec)  # Setup errors are fatal, never replaced by demo scores.
            for sample in samples:
                for condition in conditions:
                    row = {key: sample[key] for key in SCORE_FIELDS if key in sample}
                    row.update(detector=spec["name"], condition=condition, score="", status="ok", error="")
                    try:
                        with Image.open(sample["path"]) as original:
                            image = transform(original, condition)
                        score = float(detector.predict(image))
                        if not math.isfinite(score) or not 0 <= score <= 1:
                            raise ValueError("Detector must return a finite probability in [0, 1]")
                        row["score"] = score
                    except Exception as exc:
                        row.update(status="error", error=f"{type(exc).__name__}: {exc}")
                    writer.writerow(row)
                    handle.flush()
                    scores.append(row)
    write_csv(output / "failures.csv", [r for r in scores if r["status"] != "ok"], SCORE_FIELDS)
    analyze(output)
    return output


def analyze(output):
    output = Path(output)
    config = json.loads((output / "config.json").read_text())
    conditions = validate_config(config)
    scores = read_csv(output / "scores.csv")
    samples = load_manifest(output / "manifest.resolved.csv")
    expected = {(d["name"], c, s["sample_id"]) for d in config["detectors"]
                for c in conditions for s in samples}
    actual = [(r["detector"], r["condition"], r["sample_id"]) for r in scores]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError("Scores are incomplete or duplicated; finish inference before analysis")
    for row in scores:
        row["label"] = int(row["label"])
        if row["status"] == "ok":
            row["score"] = float(row["score"])
            if not math.isfinite(row["score"]) or not 0 <= row["score"] <= 1:
                raise ValueError("Invalid saved score")
    frozen = None
    if config.get("frozen_thresholds"):
        frozen = json.loads((output / "thresholds.frozen.json").read_text())
        if frozen["policy"] != config.get("threshold_policy"):
            raise ValueError("Frozen threshold policy mismatch")
    summaries, thresholds, exclusions, video_scores = [], {}, [], []
    for spec in config["detectors"]:
        name = spec["name"]
        own = [r for r in scores if r["detector"] == name]
        # A failure removes the entire video from all TEST conditions. Validation
        # eligibility depends on baseline alone; edits cannot influence calibration.
        invalid_test = {r["video_id"] for r in own if r["split"] == "test" and r["status"] != "ok"}
        invalid_val = {r["video_id"] for r in own if r["split"] == "validation" and
                       r["condition"] == "baseline" and r["status"] != "ok"}
        for video in sorted(invalid_test | invalid_val):
            exclusions.append({"detector": name, "video_id": video, "reason": "incomplete video"})
        val = [r for r in own if r["split"] == "validation" and r["condition"] == "baseline"
               and r["video_id"] not in invalid_val]
        test = [r for r in own if r["split"] == "test" and r["video_id"] not in invalid_test]
        thresholds[name] = {}
        for level in ("frame", "video"):
            validation = aggregate_videos(val) if level == "video" else val
            threshold = (frozen["thresholds"][name][level] if frozen is not None else
                         choose_threshold(validation, config.get("threshold_policy", "observed-v1")))
            thresholds[name][level] = threshold
            by_condition = {}
            for condition in conditions:
                subset = [r for r in test if r["condition"] == condition]
                by_condition[condition] = aggregate_videos(subset) if level == "video" else subset
                if level == "video":
                    video_scores.extend(by_condition[condition])
            baseline = by_condition["baseline"]
            if {r["label"] for r in baseline} != {0, 1}:
                raise ValueError(f"{name}: insufficient complete test videos in both classes; inspect failures.csv")
            base = metrics(baseline, threshold)
            for condition, rows in by_condition.items():
                result = metrics(rows, threshold)
                result.update(detector=name, level=level, condition=condition, threshold=threshold,
                              excluded_test_videos=len(invalid_test), excluded_validation_videos=len(invalid_val))
                for key in ("auc", "missed_fake_rate", "false_positive_rate"):
                    result[key + "_delta"] = result[key] - base[key]
                result.update(bootstrap(baseline, rows, threshold,
                                        config.get("bootstrap_iterations", 1000), config.get("seed", 360)))
                summaries.append(result)
    write_json(output / "thresholds.json", thresholds)
    write_csv(output / "summary.csv", summaries)
    write_csv(output / "video_scores.csv", video_scores, SCORE_FIELDS)
    write_csv(output / "excluded_videos.csv", exclusions, ["detector", "video_id", "reason"])
    from .report import render_report
    render_report(output, summaries, config)
