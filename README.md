# CS360: Deepfake detector robustness

Research foundation for **Victor Serra and Anwit Ghoroi**: measure how JPEG
compression and resizing change pretrained deepfake detection performance.

The pipeline runs now with synthetic fixtures. Real research runs require approved
data and two verified deepfake-trained checkpoints with model-specific adapters.
No pretrained detector weights or research findings are included. Xception and
EfficientNet-B4 are planned candidates; MesoInception is an alternative.

## Quick start

Use Python 3.10+ from this repository's root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
deepfake-lab demo --output data/demo
deepfake-lab run --manifest data/demo/manifest.csv --config configs/demo.json --output runs/demo
python -m unittest discover -s tests -v
```

Open `runs/demo/report.html` in your browser. These are synthetic texture scores,
**not deepfake detection results**. Use fresh output directories for subsequent
runs: the commands refuse to overwrite existing runs or datasets. This scaffold
needs only NumPy and Pillow; no GPU or dataset download is needed for the demo.
The package is also available as `python -m deepfake_lab`.

## What's included

```text
configs/                 Demo and real-experiment configuration templates
src/deepfake_lab/
  cli.py                 Command-line entry points
  io.py                  Manifests, split checks, hashes and serialization
  extract.py             FFmpeg frame extraction (10 frames/video by default)
  transforms.py          Baseline, four JPEG qualities, three resize scales
  detectors.py           Detector interface and explicitly synthetic smoke test
  pipeline.py            Inference, failure tracking, paired-cohort analysis
  metrics.py             AUC, error rates, calibration, grouped bootstrap
  report.py              HTML results and standalone SVG chart
examples/                Manifest and model-adapter templates
docs/                    Protocol, data setup, model integration and milestones
tests/                   Scientific correctness and end-to-end regression tests
data/                    Local datasets and frames (gitignored)
weights/                 Local checkpoints (gitignored)
runs/                    Scores, reports and provenance (gitignored)
output/                  Existing proposal artifacts, preserved as found
```

## Move from the demo to research

1. Follow [data setup](docs/data.md) to obtain access and construct video manifests.
   Target 100 real and 100 fake **test** videos plus separate validation data.
2. Audit checkpoint training overlap and keep related source videos together.
   Validate with `deepfake-lab validate path/to/videos.csv`.
3. Install FFmpeg, then extract frames:
   `deepfake-lab extract --manifest path/to/videos.csv --output data/frames --frames 10`.
4. Follow [model integration](docs/models.md), implement and verify the two adapters,
   and fill a copy of `configs/research.example.json`. The template intentionally
   cannot run until provenance and real adapters are supplied.
5. Run `deepfake-lab run --manifest data/frames/manifest.csv --config configs/research.json --output runs/pilot-001`.
6. Review failures and exclusions before interpreting results. Run the full
   experiment only after the pilot passes [the protocol checks](docs/protocol.md).

Use `deepfake-lab analyze runs/pilot-001` to regenerate results from saved scores
without running detectors again. All paths inside manifests are relative to the
manifest's location. Detector kwargs (including checkpoint paths) are interpreted
by the adapter, normally relative to the working directory.

## Run outputs

| File | Purpose |
| --- | --- |
| `scores.csv` | One row per detector, condition, frame; labels, groups, scores, failures |
| `video_scores.csv` | Mean frame score per included test video and condition |
| `summary.csv` | Frame/video AUC, missed-fake and false-positive rates, deltas, 95% CIs |
| `thresholds.json` | Frozen baseline-validation thresholds by detector and level |
| `failures.csv`, `excluded_videos.csv` | Explicit processing failures and cohort exclusions |
| `config.json`, `manifest.resolved.csv`, `provenance.json` | Configuration, sample identities, hashes, versions, Git revision |
| `report.html`, `auc.svg` | Readable results table and video AUC chart |

Frame-level and video-level thresholds are calibrated separately. Video results
are primary; correlated frames are not treated as independent bootstrap units.
The baseline and edits use identical complete test videos within each detector.
Different detector failures can yield different cohorts; compare their coverage.

## Repository status

This is a local Git repository. No remote has been created or content uploaded.
Existing proposal files were preserved. Dataset access, checkpoint selection,
face preprocessing, and the substantive study remain researcher tasks. See
[milestones](docs/roadmap.md). No license has been chosen for the authors' code;
dataset and checkpoint licenses remain separate.
