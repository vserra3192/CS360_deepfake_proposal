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
