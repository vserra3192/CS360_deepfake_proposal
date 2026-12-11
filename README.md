# CS360: Deepfake detector robustness

Research project by **Victor Serra and Anwit Ghoroi** measuring how JPEG compression
and resizing affect pretrained deepfake detection.

**Public repository:** https://github.com/vserra3192/CS360_deepfake_proposal

## Current status

- The experiment pipeline, synthetic demo, statistical analysis and reports work.
- Real **Xception and EfficientNet-B4** adapters use official DeepfakeBench v1.0.1
  detector checkpoints, strict state loading and SHA-256 verification.
- Face alignment follows the upstream dlib 81-landmark preprocessing. Original
  frames are aligned once to 256 × 256; edits are then applied to those fixed crops.
- Victor received FaceForensics++ access approval on December 10, 2026. A first
  c23 pilot selects 24 videos from official held-out test pairs: 12 real and 12 fake,
  with Deepfakes and Face2Face equally represented among fakes.
- Data, checkpoints, approval scripts and individual prediction logs remain local
  and gitignored. This code repository contains source and permitted aggregate findings.

The original fresh selection contains **200 evaluation + 40 calibration videos**.
Extraction and crop inspection are complete: six alignment-failure exclusions and
one approved four-video source-group exclusion leave a frozen final cohort of
**192 evaluation + 38 calibration videos**. Baseline calibration produced all four
numerical thresholds, independently verified, and **31 software tests passed**.
The full experiment has now completed and passed validation: **36,800 predictions,
zero inference failures, and exactly reproduced metrics and bootstrap intervals**.
See [full-study results and validation](docs/full-study-results.md).
[Simple figures and editable tables](docs/figures/README.md) are available for the report and presentation. See the [thresholds and exact remaining checklist](docs/preparation-and-calibration.md).

See also the [selection protocol](docs/full-study-preparation.md),
[provenance audit](docs/provenance-audit.md), and
[presentation scope wording](docs/presentation-notes.md). The checkpoint audit
could not certify independence from upstream test-based model selection; do not
call this an independently unseen benchmark.

See [pilot results](docs/pilot-results.md) for the earlier exploratory run and limitations,
[model details](docs/models.md) for provenance, and [validation](docs/validation.md)
for what has actually been tested.

## Install

Use Python 3.12 for the tested research setup. Basic demo: Python 3.10+.
If Python 3.12 is not installed on macOS, install it with `brew install python@3.12`
first. The prepared local `.venv` already exists.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

For real detector inference and face alignment:

```bash
# macOS; install Xcode command-line tools first if compiler tools are absent
brew install ffmpeg cmake
python -m pip install '.[research]'
```

On Linux, install FFmpeg, CMake and a C++ compiler using the system package manager
before installing the research extra. dlib builds from source. CPU inference is the
verified default; changing the device to MPS/CUDA requires a separate validation.
`requirements-research-tested.txt` records the direct versions used on this Mac.

For this machine's prepared bundled-Python environment, use a regular install
instead of editable mode (see docs/validation.md):

```bash
.venv/bin/python -m pip install --no-build-isolation --no-deps --force-reinstall .
```

## First real experiment

Run commands from the repository root. Existing output directories are never
silently overwritten. Reuse downloaded weights/data, but pick a new directory for
new frame extraction, alignment, planning or inference runs.

```bash
deepfake-lab fetch-weights
deepfake-lab fetch-splits
deepfake-lab plan-ffpp --output data/pilot-plan

# Obtain the official downloader through your approved access email first.
# Place it locally at the path below; NEVER commit it or the approval email.
deepfake-lab download-ffpp --manifest data/pilot-plan/videos.csv --approved-script data/access/faceforensics_download_v4.py

deepfake-lab extract --manifest data/pilot-plan/videos.csv --output data/pilot-frames --frames 10
deepfake-lab align --manifest data/pilot-frames/manifest.csv --output data/pilot-faces
deepfake-lab run --manifest data/pilot-faces/manifest.csv --config configs/pilot.json --output runs/pilot-001
```

Open `runs/pilot-001/report.html`. If extraction or alignment reports failures,
inspect the corresponding failure CSV and coverage before proceeding. Failed
videos are excluded as a whole; never silently substitute new videos based on scores.
The pilot config refuses a manifest without the required alignment marker.

`download-ffpp` uses your locally supplied official script's EU2 configuration,
requests only the selected videos, and uses HTTPS. It does not grant dataset access
or replace the dataset terms. Anwit must also agree to those terms before accessing
shared dataset files; sharing this code repository does not convey dataset access.

## Demo without research dependencies

```bash
deepfake-lab demo --output data/demo
deepfake-lab run --manifest data/demo/manifest.csv --config configs/demo.json --output runs/demo
```

These are synthetic texture scores, **not deepfake detection results**. The demo
needs only NumPy and Pillow. On the prepared local machine, these directories
already exist; use new names or open the existing report.

## What the experiment measures

Eight independent conditions: baseline; JPEG quality 95/75/50/25; and resize
75%/50%/25%. Each starts from the original aligned crop. This measures classifier
robustness on aligned faces, not face-detection robustness or video recompression.
The pilot baseline comes from already H.264-compressed c23 videos.

Thresholds are calibrated only on baseline validation scores and held fixed across
conditions, separately at frame and video level. Primary video scores are means of
frame probabilities. We report AUC, missed-fake rate, false-positive rate, changes
from baseline, and paired source-group bootstrap intervals. Test comparisons use
complete matched videos within each detector. See [protocol](docs/protocol.md).

The default pilot partitions six official test source pairs into two calibration
and four evaluation groups. Official train/val identities are excluded. This is a
small setup pilot: exact checkpoint training identities have not been independently
verified, and four evaluation groups cannot support strong statistical conclusions.

## Project layout

| Location | Purpose |
| --- | --- |
| `src/deepfake_lab/cli.py` | All command-line entry points |
| `ffpp.py`, `download.py`, `assets.py` | Pilot selection, approved downloads, verified weights |
| `extract.py`, `align.py` | Video frame extraction and fixed original face alignment |
| `transforms.py`, `pretrained.py`, `detectors.py` | Experimental edits and real/synthetic detector adapters |
| `pipeline.py`, `metrics.py`, `report.py` | Scoring, failure tracking, statistics and reports |
| `src/deepfake_lab/vendor/deepfakebench/` | Attributed upstream architectures/alignment and their license |
| `configs/` | Runnable demo/pilot configs and generic model-integration template |
| `docs/`, `examples/` | Methodology, setup instructions, examples and validation |
| `tests/`, `.github/workflows/` | Local regression tests and GitHub Actions |
| `scripts/verify_pretrained.py` | Numerical comparisons against pinned upstream sources |
| `data/`, `weights/`, `runs/` | Local media, checkpoints and outputs; contents gitignored |
| `output/` | Original proposal artifacts |

## Run outputs

| File | What it contains |
| --- | --- |
| `scores.csv` | Every detector/condition/frame score or failure |
| `video_scores.csv` | Mean scores for included test videos |
| `summary.csv` | Metrics, paired deltas, confidence intervals and coverage |
| `thresholds.json` | Frozen validation-selected thresholds |
| `failures.csv`, `excluded_videos.csv` | Failed processing and omitted videos |
| `config.json`, `manifest.resolved.csv`, `provenance.json` | Configuration, identities, hashes, code hashes and versions |
| `report.html`, `auc.svg` | Readable table and chart |

Rebuild analysis without inference with `deepfake-lab analyze runs/pilot-001`.
Run tests with `python -m unittest discover -s tests -v`. Optional inference tests
skip if research dependencies or checkpoints are absent; codec tests require FFmpeg.

## Working together

Victor and Anwit can clone the shared repository and install the same dependencies.
Download weights using `fetch-weights`, and handle approved dataset access separately.
Use separate branches for changes, fresh run names, and preserve manifests/configs
when comparing results. Do not add media or checkpoints with `git add -f`.

DeepfakeBench-derived files retain their upstream CC BY-NC 4.0 license and
attribution in the vendor directory. Dataset and model terms remain separate.
No blanket license has been selected for the authors' original project code.
