"""Use a researcher-supplied approved downloader without publishing access URLs."""
import importlib.util
import socket
import sys
from pathlib import Path, PurePosixPath
from .io import load_manifest, sha256, write_json


def download_selected(manifest, approved_script):
    # The caller must obtain approval and agree to the dataset terms first.
    # An approved script is executable code: only use the authors' supplied file.
    rows = load_manifest(manifest)
    script = Path(approved_script).resolve()
    spec = importlib.util.spec_from_file_location("approved_ffpp_downloader", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    old_argv = sys.argv
    try:
        sys.argv = [str(script), str(Path(manifest).parent), "--server", "EU2"]
        args = module.parse_args()
    finally:
        sys.argv = old_argv
    # Prefer TLS on the same author-supplied host. No mirror or alternate source.
    base_url = args.base_url.replace("http://", "https://", 1)
    old_timeout = socket.getdefaulttimeout()
    socket.setdefaulttimeout(90)
    records = []
    try:
        for index, row in enumerate(rows):
            relative = PurePosixPath(row.get("relative_path", ""))
            if (relative.is_absolute() or ".." in relative.parts or
                    relative.suffix != ".mp4" or
                    relative.parts[0] not in ("original_sequences", "manipulated_sequences")):
                raise ValueError("Invalid planned video path")
            destination = Path(row["path"])
            destination.parent.mkdir(parents=True, exist_ok=True)
            print(f"[{index+1}/{len(rows)}] {row['video_id']}", flush=True)
            module.download_file(base_url.rstrip("/") + "/" + str(relative), str(destination))
            if not destination.is_file() or not destination.stat().st_size:
                raise ValueError("Empty or missing download: " + str(destination))
            records.append({"video_id": row["video_id"], "bytes": destination.stat().st_size,
                            "sha256": sha256(destination)})
    finally:
        socket.setdefaulttimeout(old_timeout)
        write_json(Path(manifest).parent / "downloads.json", {
            "server": "EU2", "transport": "HTTPS", "approved_script_sha256": sha256(script),
            "manifest_sha256": sha256(manifest), "completed": records,
        })
    return Path(manifest)
