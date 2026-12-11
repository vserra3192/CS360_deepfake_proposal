# Crop preparation and calibration — December 10, 2026

**December 11 update:** the full experiment completed and passed validation. See
[results and validation](full-study-results.md). The preparation notes below record
the state before that run.

Extraction, crop review, numerical calibration and final cohort freezing are complete.
**The user approved exclusion of the ambiguous four-video source group. Full
evaluation has not run.**

## Face crop inspection

All 240 selected c23 videos yielded ten frames each (2,400 frames). The unchanged
upstream largest-face alignment produced 2,394 individual crops. Six failures in
six videos reproduced with serial alignment. The predeclared whole-video rule
excluded those six videos, including their 54 otherwise alignable frames. No
replacement frames or videos were selected.

Before visual exclusions, alignment retained 234 videos and 2,340 crops. After the
approved four-video source-group exclusion, the frozen cohort has **230 videos and
2,300 RGB 256 × 256 crops**, ten per video:

| Split | Real | Deepfakes | Face2Face | Videos | Source groups |
|---|---:|---:|---:|---:|---:|
| Calibration | 20 | 8 | 10 | 38 | 10 |
| Evaluation, final | 96 | 47 | 49 | 192 | 48 |

All source-frame hashes matched, and there are no exact crop duplicates across
splits (all 2,340 crop hashes are unique). Twelve parallel alignment outputs matched
serial upstream crops pixel-for-pixel. All 30 crop contact sheets (128px thumbnails
of every crop), 12 midpoint source-context sheets, and the excluded-video montage
were visually reviewed. This is screening, not a pixel-level manipulation-mask audit.

The 193 black-padding/low-variation warnings were retained: these crops contain
faces with natural pose/exposure/resolution variation and alignment padding. They
were not excluded for looking difficult. Failures disproportionately removed
Deepfakes (four fake videos and two originals), so report the actual method counts
and acknowledge preprocessing selection bias.

One evaluation source group contains two prominent presenters. Largest-face
selection switches between them, creating possible crop-label ambiguity for a
fake-labeled video. At the user's explicit direction, the entire four-video source
group was excluded before any evaluation scoring, retaining 192 evaluation videos:
96 real, 47 Deepfakes and 49 Face2Face, in 48 source groups. No replacements were
selected, and calibration contains none of this group. The original selection and
pre-exclusion alignment manifest remain preserved; exclusion means removal from
analysis, not deletion of source media.

Local review evidence is in `data/fresh-qc/`, with alignment logs and manifests in
`data/fresh-faces/`. Images, individual scores and detailed exclusions stay local.

## Numerical thresholds — complete

The declared `midpoint-v2` rule maximizes baseline calibration balanced accuracy;
ties choose the candidate closest to 0.5, then the larger candidate. It accounts
for the actual 20-real/18-fake calibration balance. Predict fake when the detector's
score is **greater than or equal to** the threshold. Video scores are means of ten
frame probabilities, with thresholds selected separately from frame thresholds.

| Detector | Frame threshold | Mean-video threshold |
|---|---:|---:|
| Xception | 0.9448642134666443 | 0.7414323411881925 |
| EfficientNet-B4 | 0.9334405660629272 | 0.9004228681325912 |

All 380 baseline calibration crops were scored by both detectors: 760 successful
predictions. No fresh evaluation detector inference was performed. Independent
brute-force optimization agrees exactly with the production selector for all four
thresholds. The same thresholds must be used for every evaluation edit; do not
retune after seeing test results.

The full-precision artifact is `runs/full-calibration/thresholds.frozen.json`;
[the public calibration audit](calibration-audit.json) records numeric thresholds,
software hashes, calibration fingerprint, and aggregate **fit-set** metrics. Those
metrics are not held-out results and must not be reported as full-study performance.
The artifact SHA-256 is
`fa3e00519709d179e9888584437d92a03ac017410f1856bf9823a6d1ad8a00ae`.

Calibration ran using `data/fresh-faces/calibration-config.json`, which commits to
the 234 prepared videos while opening only validation images. The final experiment
config now enforces the 230-video prepared cohort using
`data/fresh-faces/manifest.ready.csv` and
`configs/full-study.preparation-lock.json`. The original 240-video selection lock
is preserved. All four saved thresholds, calibration image/model fingerprint,
software and score-file hashes, and ten-frame coverage verified again against the
final manifest. No thresholds were changed or recalculated from evaluation data.

## Exactly what remains

1. Launch the full experiment from the clean committed configuration when ready.
   No further eligibility decision, downloading, extraction or calibration is needed.
   Both detectors will run across all eight conditions using the frozen thresholds.
2. Verify completed scoring, failures and matched-video coverage. Review baseline
   and edited AUC, missed-fake rates, false-positive rates, paired changes and
   source-group bootstrap confidence intervals. Report any further exclusions and
   avoid presenting correlated frames as independent sample sizes.
3. Prepare final tables/figures and write the methods, results, limitations and
   conclusion. Describe edits to aligned 256px face crops from c23 videos, not
   whole-video recompression or finding faces in degraded footage.
4. Have Victor and Anwit review the interpretation and presentation; publish code
   and permitted aggregate results while keeping dataset media and weights local.

Retain the checkpoint-audit limitation: this is descriptive paired robustness of
fixed released weights. Upstream test-based checkpoint selection cannot be ruled
out. Certifying unseen-data generalization would require separate checkpoint-history
evidence or independently trained/selected weights; it is not required for the
stated descriptive experiment.

## Reproduction and launch

The preparation helper uses the unchanged upstream alignment in independent worker
processes; its nonzero exit on six exclusions deliberately requires review:

```bash
.venv/bin/python scripts/prepare_fresh_faces.py --workers 4
.venv/bin/python scripts/inspect_fresh_crops.py --output data/fresh-qc
```

Do not rerun preparation or freezing over existing directories. The freeze helper
has already been run with `--exclude-source-group` set to the group recorded in
local `data/fresh-qc/visual-review.json`. It preserves the original manifest and
writes a separate final ready manifest. To recheck readiness and, when requested,
launch evaluation:

```bash
.venv/bin/python scripts/verify_calibration.py
.venv/bin/deepfake-lab run --manifest data/fresh-faces/manifest.ready.csv \
  --config configs/full-study.json --output runs/full-study-001
```

The freeze helper writes `manifest.ready.csv`, a private exclusion list, and public
`configs/full-study.preparation-lock.json`; it updates the enforced cohort hash in
`configs/full-study.json` without changing model, edit or threshold policy. The
original 240-video selection lock remains intact. The verification helper performs
no inference and rechecks hashes, exact calibration coverage and all four thresholds.
The full-run command above has **not** been executed.
