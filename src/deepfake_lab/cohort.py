"""Fresh FF++ selection, grouped by manipulation pairs AND original YouTube source."""
import json
import random
from collections import defaultdict
from pathlib import Path

from .assets import FFPP_REVISION, download_verified
from .ffpp import SPLIT_HASHES
from .io import FIELDS, load_manifest, sha256, write_csv, write_json

CONVERSION_HASH = "2d5e03a3d4bd47ef0e8c84881f595ca1e1ba191928fa50dcd30a470a7173612f"


def fetch_sources(directory):
    destination = Path(directory) / "conversion_dict.json"
    download_verified(
        f"https://raw.githubusercontent.com/ondyari/FaceForensics/{FFPP_REVISION}/dataset/conversion_dict.json",
        destination, CONVERSION_HASH)
    return destination


def source_components(splits, conversion):
    """Transitive components across ALL splits, not just the candidate test pool."""
    ids = [x for pairs in splits.values() for pair in pairs for x in pair]
    if len(ids) != len(set(ids)) or set(ids) != set(conversion):
        raise ValueError("Official split IDs must be unique and exactly covered by source metadata")
    parent = {x: x for x in ids}

    def find(x):
        while x != parent[x]:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def join(a, b):
        a, b = find(a), find(b)
        parent[max(a, b)] = min(a, b)

    sources = {}
    for x in sorted(ids):
        parts = conversion[x].split()
        if len(parts) != 2 or not parts[1].isdigit():
            raise ValueError("Malformed original-source mapping")
        source = parts[0]
        if source in sources:
            join(x, sources[source])
        sources[source] = x
    for pairs in splits.values():
        for a, b in pairs:
            join(a, b)
    return {x: find(x) for x in ids}


def allocate(components, validation_pairs, test_pairs, seed):
    """Exact requested pair counts, without breaking multi-pair source groups."""
    if min(validation_pairs, test_pairs) < 2:
        raise ValueError("Use at least two pairs per split")
    ordered = sorted(components)
    random.Random(seed).shuffle(ordered)
    states = {(0, 0): ((), ())}
    for group in ordered:
        size = len(components[group])
        updated = dict(states)
        for (v, t), (vg, tg) in states.items():
            if v + size <= validation_pairs:
                updated.setdefault((v + size, t), (vg + (group,), tg))
            if t + size <= test_pairs:
                updated.setdefault((v, t + size), (vg, tg + (group,)))
        states = updated
    if (validation_pairs, test_pairs) not in states:
        raise ValueError("Cannot allocate requested pair counts without source leakage")
    return states[validation_pairs, test_pairs]


def plan_fresh(root, metadata, pilot_selection, output, validation_pairs=10, test_pairs=50, seed=361):
    root, metadata, output = Path(root).resolve(), Path(metadata), Path(output).resolve()
    data = {}
    for split, expected in SPLIT_HASHES.items():
        path = metadata / f"{split}.json"
        if sha256(path) != expected:
            raise ValueError("Unexpected official split hash: " + split)
        data[split] = json.loads(path.read_text())
    source_path = metadata / "conversion_dict.json"
    if sha256(source_path) != CONVERSION_HASH:
        raise ValueError("Unexpected original-source mapping hash")
    conversion = json.loads(source_path.read_text())
    groups = source_components(data, conversion)
    pilot = json.loads(Path(pilot_selection).read_text())
    pilot_pairs = {tuple(sorted(pair)) for pair in pilot["selected_pairs"]}
    official_pairs = {tuple(sorted(pair)) for pair in data["test"]}
    if not pilot_pairs or not pilot_pairs <= official_pairs:
        raise ValueError("Pilot exclusions must be nonempty official test pairs")
    blocked_ids = {x for split in ("train", "val") for pair in data[split] for x in pair}
    blocked_ids.update(x for pair in pilot_pairs for x in pair)
    blocked_groups = {groups[x] for x in blocked_ids}
    eligible = defaultdict(list)
    for pair in sorted(official_pairs):
        if groups[pair[0]] not in blocked_groups:
            eligible[groups[pair[0]]].append(pair)
    val_groups, test_groups = allocate(eligible, validation_pairs, test_pairs, seed)
    rows, selected = [], {}
    for split, chosen in (("validation", val_groups), ("test", test_groups)):
        selected[split] = []
        for group in chosen:
            for first, second in eligible[group]:
                index = len(selected[split])
                selected[split].append([first, second])
                directions = [(first, second), (second, first)]
                if index % 2:
                    directions.reverse()
                entries = [("original", first, 0), ("original", second, 0)]
                entries += [(method, f"{a}_{b}", 1) for method, (a, b) in
                            zip(("Deepfakes", "Face2Face"), directions)]
                for method, name, label in entries:
                    relative = ((Path("original_sequences/youtube") if not label else
                                 Path("manipulated_sequences") / method) / "c23" / "videos" / (name + ".mp4"))
                    identity = f"ffpp_{method}_{name}"
                    rows.append(dict(sample_id=identity, video_id=identity,
                                     source_group=f"ffpp_source_{group}", path=str(root / relative),
                                     label=label, split=split, method=method, relative_path=relative.as_posix()))
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "videos.csv", rows, FIELDS + ["relative_path"])
    load_manifest(output / "videos.csv")
    # Portable commitment: independent of a collaborator's absolute data directory.
    portable = [{k: v for k, v in r.items() if k != "path"} for r in rows]
    write_json(output / "cohort.portable.json", portable)
    audit = {
        "version": 1, "seed": seed, "compression": "c23", "official_split": "test",
        "official_revision": FFPP_REVISION, "split_hashes": SPLIT_HASHES,
        "conversion_sha256": CONVERSION_HASH, "pilot_selection_sha256": sha256(pilot_selection),
        "excluded_pilot_pairs": len(pilot_pairs), "eligible_pairs": sum(map(len, eligible.values())),
        "eligible_source_groups": len(eligible), "validation_pairs": validation_pairs,
        "test_pairs": test_pairs, "validation_source_groups": len(val_groups),
        "test_source_groups": len(test_groups), "validation_videos": 4 * validation_pairs,
        "test_videos": 4 * test_pairs, "cohort_sha256": sha256(output / "cohort.portable.json"),
        "checkpoint_independence": "NOT CERTIFIED: upstream test-based checkpoint selection is possible",
        "freshness": "Disjoint from supplied pilot, official train/val, and calibration by connected original-source components; not a person-identity audit",
    }
    write_json(output / "selection.json", dict(audit, selected_pairs=selected))
    write_json(output / "audit.json", audit)
    return output / "videos.csv"


def verify_cohort(samples, expected_sha256):
    """Verify prepared frames retain exactly the committed videos and grouping."""
    import hashlib
    videos = {}
    for row in samples:
        record = dict(sample_id=row['video_id'], video_id=row['video_id'],
                      source_group=row['source_group'], label=row['label'],
                      split=row['split'], method=row['method'],
                      relative_path=row.get('relative_path'))
        if row['video_id'] in videos and videos[row['video_id']] != record:
            raise ValueError('Inconsistent prepared-video metadata')
        videos[row['video_id']] = record
    digest = hashlib.sha256((json.dumps(list(videos.values()), indent=2, allow_nan=False) + '\n').encode()).hexdigest()
    if digest != expected_sha256:
        raise ValueError('Input videos/order/grouping do not match the frozen cohort commitment')
