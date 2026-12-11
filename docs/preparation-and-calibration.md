# Crop preparation and calibration — December 10, 2026

Extraction and numerical calibration are complete. **Final evaluation eligibility is
pending one visual-review decision; full evaluation has not run.**

## Face crop inspection

All 240 selected c23 videos yielded ten frames each (2,400 frames). The unchanged
upstream largest-face alignment produced 2,394 individual crops. Six failures in
six videos reproduced with serial alignment. The predeclared whole-video rule
excluded those six videos, including their 54 otherwise alignable frames. No
replacement frames or videos were selected.

The resulting 234-video preparation has 2,340 RGB 256 × 256 crops:

| Split | Real | Deepfakes | Face2Face | Videos | Source groups |
|---|---:|---:|---:|---:|---:|
| Calibration | 20 | 8 | 10 | 38 | 10 |
| Evaluation, before pending visual decision | 98 | 48 | 50 | 196 | 49 |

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
fake-labeled video. The recommendation is to exclude the entire four-video source
group before evaluation scoring, retaining 192 evaluation videos: 96 real,
47 Deepfakes and 49 Face2Face, in 48 source groups. **This recommendation has not
been applied; the user's eligibility choice is pending.** Keeping the group instead
requires disclosing this ambiguity. Calibration contains none of this source group.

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
config still commits to the original selection until the pending review decision
is resolved. Its current rejection of the smaller manifest is intentional.
Changing only evaluation eligibility does not alter calibration inputs or thresholds;
verify the artifact again against the final ready manifest before inference.

## Exactly what remains

Before the full run:

1. Resolve the four-video presenter-switching group: exclude the group as recommended,
   or retain it with the label-ambiguity disclosure. Freeze the resulting ready manifest
   and preparation commitment; preserve the original selection lock and exclusion log.
2. Verify the existing frozen thresholds against that final manifest, commit the
   final configuration, and launch from a clean checkout. No further calibration,
   dataset downloading or face extraction is needed for this study.
3. Retain the checkpoint-audit limitation in the study's claims: this is descriptive
   paired robustness of fixed released weights. Upstream test-based checkpoint
   selection cannot be ruled out. Certifying unseen-data generalization would require
   separate checkpoint-history evidence or independently trained/selected weights;
   it is not required for the stated descriptive experiment.

To finish the research after that:

4. Run both detectors across all eight conditions with the fixed thresholds.
5. Verify completed scoring, failures and matched-video coverage. Review baseline
   and edited AUC, missed-fake rates, false-positive rates, paired changes and
   source-group bootstrap confidence intervals. Report any further exclusions and
   avoid presenting correlated frames as independent sample sizes.
6. Prepare final tables/figures and write the methods, results, limitations and
   conclusion. Describe the actual scope: edits to aligned 256px face crops from
   c23 videos, not whole-video recompression or finding faces in degraded footage.
7. Have Victor and Anwit review the interpretation and presentation; publish code
   and permitted aggregate results while keeping dataset media and weights local.

## Reproduction and launch

The preparation helper uses the unchanged upstream alignment in independent worker
processes; its nonzero exit on six exclusions deliberately requires review:

```bash
.venv/bin/python scripts/prepare_fresh_faces.py --workers 4
.venv/bin/python scripts/inspect_fresh_crops.py --output data/fresh-qc
```

Do not rerun these over existing directories. After the pending eligibility choice,
freeze once using `scripts/freeze_prepared_cohort.py`: use
`--exclude-source-group <group-from-local-visual-review.json>` only if the recommended exclusion is chosen,
or omit the flag for the documented retention choice. Then:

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
