# Validation record

## December 10, 2026: real experiment setup

Tested locally on macOS arm64 / Python 3.12.16. Direct research dependency versions
are recorded in `requirements-research-tested.txt`; this is a tested snapshot,
not a cross-platform or transitive lockfile. FFmpeg/ffprobe 9.1 were installed.

- **23 tests passed**, including the original scientific-correctness tests and new
  official-split planning, training-overlap rejection, metadata hash validation,
  real-codec extraction, face alignment, checkpoint integrity, deterministic
  inference, and required-preprocessing checks.
- Both official checkpoints loaded with strict state matching and SHA-256 checks.
- Both adapters matched independently invoked upstream network forwards exactly
  on a face image in baseline, JPEG-25 and resize-25 conditions: six comparisons,
  maximum absolute probability difference 0.0 on CPU.
- The source files used for numerical comparison were fetched at upstream revision
  `f188b1c105465e2e5377eb536a95022ae0e4522d`. The local comparison output includes
  their hashes at `runs/model-verification.json`.
- The approved pilot download contains 24 videos (47,404,979 bytes total). All 240
  requested frames extracted and aligned successfully; representative face crops
  were visually inspected. Every video had ten distinct extracted-frame hashes,
  with no exact original-frame duplicate crossing calibration/test. See
  pilot-results.md for the completed scoring run.
- The real run completed 3,840 frame scores, 256 video-condition scores and 32
  summary rows, with zero inference failures or video exclusions.

The numerical checks verify adapter/preprocessing equivalence on a small reference
set. They do not establish detection accuracy, training provenance, or equivalence
to an upstream published benchmark score. GPU/MPS behavior has not been validated.
Exact checkpoint training identities and underlying source identity relationships
remain an audit limitation.

The included scikit-image version emits a deprecation warning for the upstream
alignment estimation API. Its current computation succeeds; the call was retained
for upstream fidelity. Future dependency upgrades require re-running comparisons.

## Environment usage

This machine's prepared bundled Python did not activate editable-install `.pth`
paths. Its `.venv` uses a regular installation and inherits bundled NumPy/Pillow.
After editing source, reinstall before invoking the installed CLI:

```bash
.venv/bin/python -m pip install --no-build-isolation --no-deps --force-reinstall .
PATH="/opt/homebrew/bin:$PATH" .venv/bin/python -m unittest discover -s tests -v
```

A normal standalone Python setup can use the README's editable installation. Build
a fresh environment for the larger study and record all resolved package versions.
Optional pretrained tests skip on environments without weights/research libraries;
FFmpeg tests skip if the executables are absent. CI does not download licensed data.

The repository was changed to public on December 10 at Victor's explicit request,
and GitHub confirmed `private: false`. Dataset media, checkpoints, approval script
and individual score files are gitignored. The earlier
December 9 notes saying there was no remote or commit are obsolete. GitHub Actions
execution is separate from the local validation documented here.

## December 9 foundation

The initial 16 tests passed and the synthetic demonstration produced 576 scores
from 72 frames across eight conditions. It remains available locally under
`runs/demo`, clearly labeled as synthetic and unsuitable as research evidence.

## Fresh-study preparation verification — December 10, 2026

**31 tests passed against the installed package**, including both pretrained
checkpoint inference checks and the alignment/FFmpeg integrations. The rebuilt
local environment completed the suite in about 18 seconds. Earlier cloud-backed
imports stalled; the original environment is preserved and `.venv` now points to
local cache storage using the same recorded direct dependency versions.

New checks cover exact balanced-accuracy threshold optimization with imbalanced
classes, gap midpoint selection, tied/extreme/nonfinite and adjacent-float scores,
legacy threshold preservation, transitive source relationships, exact component
allocation, changed cohort rejection and incomplete frame counts. Calibration
succeeds even when evaluation images are absent, and full inference uses its frozen
thresholds rather than selecting them again. Changed calibration inputs are
rejected before inference. Existing tests verify that evaluation and edited
calibration scores cannot affect thresholds.

The real fresh selection reproduced identically with a different absolute data
root. Its committed portable hash is stable; removing a video is rejected. All
four original pilot thresholds reproduced exactly with `observed-v1`, and the
historical pilot results were not rewritten.

The 240 fresh videos (446,602,987 bytes) passed full FFmpeg decoding, local download
hash verification and original-source overlap checks. All three model/predictor
hashes matched. See [aggregate audit](cohort-audit.json). This verifies assets and
pipeline behavior; it does not resolve the upstream model-selection history
identified in [provenance-audit.md](provenance-audit.md).

No detector inference has been run on the fresh evaluation cohort. Baseline calibration is now complete; see the [calibration record](preparation-and-calibration.md).

## Crop and numerical calibration verification — December 10, 2026

All 31 tests passed again after crop preparation. All 2,400 requested frames were
extracted; six independently reproduced alignment failures led to six whole-video
exclusions. Twelve parallel crops matched serial upstream alignment exactly. All
2,340 retained crops passed size/mode/hash checks and were reviewed on contact sheets.

Both detectors scored every one of the 380 baseline calibration crops. The saved
760 predictions contain validation rows only, exactly once per detector/sample.
The frozen artifact, score-file hash, software hashes and calibration fingerprint
verified; independent brute-force threshold optimization reproduced all four values.
The user approved exclusion of the ambiguous four-video evaluation source group.
The final 230-video/2,300-crop manifest passed cohort-hash, ten-frame coverage and
frozen calibration verification. All four thresholds remain unchanged; no evaluation
detector scores were generated. See preparation-and-calibration.md for details.

## Full-study run verification — December 11, 2026

The user completed `runs/full-study-001`. The [validation audit](full-study-validation.json)
and [results](full-study-results.md) confirm complete scoring, unchanged frozen inputs
and thresholds, zero failures, exact independent point-metric agreement, and byte-for-byte
reproduction of analysis outputs including bootstrap intervals. Historical statements
above saying full inference had not run describe the December 10 preparation state.
