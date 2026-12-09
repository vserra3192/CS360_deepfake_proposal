"""Strict manifests and small serialization helpers."""
import csv
import hashlib
import json
from pathlib import Path

FIELDS = ["sample_id", "video_id", "source_group", "path", "label", "split", "method"]


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path):
    path = Path(path).resolve()
    rows = read_csv(path)
    if not rows:
        raise ValueError("Manifest must contain samples")
    seen, paths, groups, videos = set(), set(), {}, {}
    for row in rows:
        if any(not row.get(key) for key in FIELDS):
            raise ValueError(f"Required nonempty fields: {FIELDS}")
        if row["label"] not in ("0", "1") or row["split"] not in ("validation", "test"):
            raise ValueError("Labels must be 0=real or 1=fake; splits validation/test")
        row["label"] = int(row["label"])
        if row["sample_id"] in seen:
            raise ValueError("Duplicate sample_id: " + row["sample_id"])
        seen.add(row["sample_id"])
        resolved = (path.parent / row["path"]).resolve()
        if resolved in paths:
            raise ValueError("Duplicate media path: " + str(resolved))
        paths.add(resolved)
        row["path"] = str(resolved)
        group, split = row["source_group"], row["split"]
        if group in groups and groups[group] != split:
            raise ValueError("Source group leaks across splits: " + group)
        groups[group] = split
        meta = (row["label"], group, split, row["method"])
        if row["video_id"] in videos and videos[row["video_id"]] != meta:
            raise ValueError("Inconsistent video metadata: " + row["video_id"])
        videos[row["video_id"]] = meta
    for split in ("validation", "test"):
        if {r["label"] for r in rows if r["split"] == split} != {0, 1}:
            raise ValueError(f"{split} must contain both classes")
    return rows
