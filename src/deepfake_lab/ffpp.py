"""Plan a balanced pilot from disjoint official FF++ test pairs."""
import json
import random
from pathlib import Path

from .assets import FFPP_REVISION, download_verified
from .io import FIELDS, load_manifest, sha256, write_csv, write_json

SPLIT_HASHES = {
    "train": "e59386911255e6fb0a79a7808ec2210536b8c0474268342694c4bca766d1b347",
    "val": "b48cc511f66938e05356aaa9c67e150b1e3638c355db3d745225b0022884b36e",
    "test": "886f5a0da623c25820692e0d8dc33d197ddb1db527a7f1cfcb9bcbca60fe4f40",
}


def fetch_splits(directory):
    directory = Path(directory)
    for split, expected in SPLIT_HASHES.items():
        url = f"https://raw.githubusercontent.com/ondyari/FaceForensics/{FFPP_REVISION}/dataset/splits/{split}.json"
        download_verified(url, directory / f"{split}.json", expected)
    write_json(directory / "provenance.json", {"revision": FFPP_REVISION, "sha256": SPLIT_HASHES})
    return directory


def plan(root, splits, output, validation_groups=2, test_groups=4, seed=360, compression="c23"):
    if min(validation_groups, test_groups) < 2:
        raise ValueError("Use at least two source pairs per split")
    if compression not in ("raw", "c23", "c40"):
        raise ValueError("Unsupported dataset compression")
    splits, root, output = Path(splits), Path(root).resolve(), Path(output).resolve()
    data = {}
    for split, expected in SPLIT_HASHES.items():
        path = splits / f"{split}.json"
        if sha256(path) != expected:
            raise ValueError(f"Unexpected official {split} split hash")
        data[split] = json.loads(path.read_text())
    excluded = {x for split in ("train", "val") for pair in data[split] for x in pair}
    pairs = sorted(tuple(sorted(pair)) for pair in data["test"])
    # Official pairs are disjoint. Fail rather than split a connected relationship.
    identities = [x for pair in pairs for x in pair]
    if len(set(identities)) != len(identities) or excluded.intersection(identities):
        raise ValueError("Overlapping official source pairs; connected-component audit required")
    if validation_groups + test_groups > len(pairs):
        raise ValueError("Requested more groups than the official held-out split contains")
    random.Random(seed).shuffle(pairs)
    selected = pairs[:validation_groups + test_groups]
    rows = []
    for index, (first, second) in enumerate(selected):
        split = "validation" if index < validation_groups else "test"
        group = f"ffpp_{first}_{second}"
        # Two real and two fake per pair; one fake per manipulation method.
        # Swap direction assignment by group index to balance method/direction.
        directions = [(first, second), (second, first)]
        if index % 2:
            directions.reverse()
        entries = [("original", first, 0), ("original", second, 0)]
        entries += [(method, f"{a}_{b}", 1) for method, (a, b) in
                    zip(("Deepfakes", "Face2Face"), directions)]
        for method, name, label in entries:
            relative = (Path("original_sequences/youtube") if not label else
                        Path("manipulated_sequences") / method) / compression / "videos" / (name + ".mp4")
            identity = f"ffpp_{method}_{name}"
            rows.append(dict(sample_id=identity, video_id=identity, source_group=group,
                             path=str(root / relative), label=label, split=split, method=method,
                             relative_path=relative.as_posix()))
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "videos.csv", rows, FIELDS + ["relative_path"])
    load_manifest(output / "videos.csv")
    write_json(output / "selection.json", {
        "seed": seed, "compression": compression, "official_split": "test",
        "official_revision": FFPP_REVISION, "split_hashes": SPLIT_HASHES,
        "validation_groups": validation_groups, "test_groups": test_groups,
        "selected_pairs": selected, "videos": len(rows),
        "methods": ["Deepfakes", "Face2Face"],
        "overlap_note": "Official train and val IDs excluded. Released checkpoint identities not independently enumerated; this is a pilot, not a certified unseen-data benchmark. Grouping uses supplied source pairs, not a separate YouTube identity audit.",
    })
    return output / "videos.csv"
