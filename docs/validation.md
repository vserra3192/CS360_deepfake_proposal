# Foundation validation

Validated locally on December 9, 2026, using Python 3.12.16, NumPy 2.3.5 and
Pillow 13.0.0 from the available bundled runtime.

- Built and installed the package into `.venv`.
- Passed 16 unittest tests covering manifest constraints, tied-score AUC against
  a pairwise reference, error rates, threshold calibration, grouped bootstrap,
  independent transforms, video averaging, failure exclusions, invalid scores,
  incomplete-run rejection and deterministic re-analysis.
- Ran the public CLI on 72 synthetic frames from 24 synthetic videos, producing
  576 scores across eight conditions and 16 frame/video summary rows.
- The generated `runs/demo/report.html` is a pipeline demonstration, not scientific evidence.

The bundled interpreter did not activate editable-install `.pth` paths, so the
prepared local environment uses a regular package installation. After changing
source code in this environment, reinstall with:

```bash
.venv/bin/python -m pip install --no-build-isolation --no-deps --force-reinstall .
.venv/bin/python -m unittest discover -s tests -v
```

For a normal standalone Python installation, the README's editable installation
is the intended development workflow. This machine's prepared environment inherits
bundled NumPy/Pillow; create a fresh isolated environment for the actual study.

FFmpeg extraction was not integration-tested because ffmpeg/ffprobe are absent.
Real detector inference, GPU behavior, dataset overlap and face preprocessing were
not validated because no dataset/checkpoints were provided. The GitHub Actions
workflow is supplied but has not run on a remote. There is no remote or initial
commit yet; commit reviewed code before collecting research results.
