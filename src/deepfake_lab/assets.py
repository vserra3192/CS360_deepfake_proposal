"""Reproducible public model downloads; never fetch restricted dataset media."""
import urllib.request
from pathlib import Path
from .io import sha256, write_json
from .pretrained import ASSETS

UPSTREAM_REVISION = "f188b1c105465e2e5377eb536a95022ae0e4522d"
FFPP_REVISION = "b952e41cba017eb37593c39e12bd884a934791e1"


def download_verified(url, destination, expected):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if sha256(destination) != expected:
            raise ValueError(f"Existing file hash mismatch: {destination}; preserve it and investigate")
        return
    partial = destination.with_suffix(destination.suffix + ".part")
    try:
        urllib.request.urlretrieve(url, partial)
        if sha256(partial) != expected:
            raise ValueError("Downloaded asset hash mismatch: " + str(destination))
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)


def fetch_weights(directory):
    directory = Path(directory)
    records = {}
    for name, asset in ASSETS.items():
        url = f'https://github.com/SCLBD/DeepfakeBench/releases/download/{asset["release"]}/{asset["filename"]}'
        download_verified(url, directory / asset["filename"], asset["sha256"])
        records[name] = dict(asset, url=url)
    write_json(directory / "provenance.json", {"source_revision": UPSTREAM_REVISION, "assets": records})
    return directory
