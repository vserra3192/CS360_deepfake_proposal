"""FFmpeg extraction at evenly spaced timestamps; no silent failed videos."""
import json
import shutil
import subprocess
from pathlib import Path
from .io import FIELDS, load_manifest, write_csv, write_json


def extract(manifest, output, frames=10):
    if frames < 1:
        raise ValueError("frames must be positive")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("Install FFmpeg (including ffprobe) to extract videos")
    videos = load_manifest(manifest)
    if len({r["video_id"] for r in videos}) != len(videos):
        raise ValueError("Video manifest must have exactly one row per video")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    rows, failures = [], []
    for index, video in enumerate(videos):
        current = []
        try:
            probe = json.loads(subprocess.check_output([
                "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                "stream=duration:format=duration", "-of", "json", video["path"]], text=True))
            streams = probe.get("streams", [])
            if not streams:
                raise ValueError("No video stream")
            duration = float(streams[0].get("duration", probe.get("format", {}).get("duration", 0)))
            if not 0 < duration < float("inf"):
                raise ValueError("Invalid video duration")
            for frame in range(frames):
                timestamp = duration * (frame + .5) / frames
                filename = f"video_{index:05d}_frame_{frame:03d}.png"
                subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", video["path"],
                                "-ss", str(timestamp), "-map", "0:v:0", "-frames:v", "1",
                                str(output / filename)], check=True, capture_output=True)
                if not (output / filename).is_file():
                    raise ValueError("No frame decoded at requested timestamp")
                current.append(dict(video, sample_id=f"video_{index:05d}_frame_{frame:03d}",
                                    path=filename, timestamp_seconds=timestamp))
            rows.extend(current)
        except Exception as exc:
            failures.append({"video_id": video["video_id"], "error": str(exc)})
    write_csv(output / "manifest.csv", rows, list(videos[0]) + ["timestamp_seconds"])
    write_csv(output / "extraction_failures.csv", failures, ["video_id", "error"])
    write_json(output / "extraction.json", {"frames_per_video": frames,
               "sampling": "bin-center timestamps over video duration", "source_manifest": str(Path(manifest).resolve()),
               "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0]})
    if failures:
        raise RuntimeError(f"{len(failures)} videos failed; inspect extraction_failures.csv before proceeding")
    return output / "manifest.csv"
