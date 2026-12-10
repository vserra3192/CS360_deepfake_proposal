# First real pilot — December 10, 2026

**Preliminary setup experiment, not the final study.**

The run completed with 24 approved FaceForensics++ c23 videos: 12 real and 12 fake.
The fakes are balanced across Deepfakes and Face2Face. Ten frames per video yielded
240 aligned face crops. Eight videos (two source pairs) calibrated thresholds;
16 videos (four source pairs, eight real/eight fake) supplied evaluation. Both
detectors scored all eight conditions, producing 3,840 frame-score rows.

There were zero extraction, alignment or inference failures and zero excluded
videos. Every video had ten distinct extracted-frame hashes, and no exact frame
duplicate crossed calibration and evaluation. Selection was frozen before scoring.

## Video-level results

| Detector | Condition | AUC | Δ AUC | Missed fakes | False positives |
| --- | --- | ---: | ---: | ---: | ---: |
| xception | baseline | 1.0000 | +0.0000 | 25.0% | 0.0% |
| xception | jpeg_95 | 1.0000 | +0.0000 | 25.0% | 0.0% |
| xception | jpeg_75 | 1.0000 | +0.0000 | 50.0% | 0.0% |
| xception | jpeg_50 | 0.9531 | -0.0469 | 50.0% | 0.0% |
| xception | jpeg_25 | 0.9062 | -0.0938 | 75.0% | 0.0% |
| xception | resize_75 | 1.0000 | +0.0000 | 25.0% | 0.0% |
| xception | resize_50 | 0.9844 | -0.0156 | 50.0% | 0.0% |
| xception | resize_25 | 1.0000 | +0.0000 | 50.0% | 0.0% |
| efficientnetb4 | baseline | 0.9688 | +0.0000 | 37.5% | 0.0% |
| efficientnetb4 | jpeg_95 | 0.9688 | +0.0000 | 37.5% | 0.0% |
| efficientnetb4 | jpeg_75 | 0.9688 | +0.0000 | 37.5% | 0.0% |
| efficientnetb4 | jpeg_50 | 0.9688 | +0.0000 | 37.5% | 0.0% |
| efficientnetb4 | jpeg_25 | 0.8906 | -0.0781 | 75.0% | 0.0% |
| efficientnetb4 | resize_75 | 0.9688 | +0.0000 | 37.5% | 0.0% |
| efficientnetb4 | resize_50 | 0.9531 | -0.0156 | 62.5% | 0.0% |
| efficientnetb4 | resize_25 | 0.9062 | -0.0625 | 50.0% | 0.0% |

![Video AUC by detector and condition](pilot-auc.svg)

The [aggregate CSV](pilot-summary.csv) includes both frame and video results,
all metric deltas, 95% paired source-group bootstrap intervals and valid replicate
counts. No dataset frames, video identities or individual predictions are included
in these shared aggregate outputs.

## What this pilot tells us

JPEG quality 25 lowered video AUC from 1.0000 to 0.90625 for Xception and from
0.96875 to 0.890625 for EfficientNet-B4. The missed-fake rate at the fixed validation
threshold increased to 75% for both detectors. These are observations on eight
fake evaluation videos, not population estimates or a demonstrated universal weakness.

Resizing did not have a consistent monotonic effect. Xception retained AUC 1.0
at resize-25 while missing more fakes at the fixed threshold. AUC measures score
ranking across all thresholds; it does not imply zero errors at the chosen threshold.

## Calibration and uncertainty

Video thresholds were 0.97237118 for Xception and 0.97259633 for EfficientNet-B4,
selected by balanced accuracy on baseline calibration scores and then frozen.
Frame thresholds were selected separately. Only eight calibration videos were
available, so these operating thresholds are unstable. They were not adjusted
after viewing evaluation scores.

Intervals use 1,000 paired group bootstrap draws, seed 360. With only four evaluation
groups, bootstrap intervals are coarse. A degenerate interval such as [1,1] for
perfect observed AUC is not proof of perfect population performance. Error-rate
steps of 12.5 percentage points correspond to one of the eight class-specific videos.

## Scope and reproducibility

- The baseline is already H.264-compressed c23, not a lossless control.
- Edits are applied to fixed 256-pixel aligned crops, not complete video frames.
- Released checkpoint training identities are not independently enumerated. All
  official FF++ train/val IDs were excluded, but a complete identity audit remains.
- Upstream training configs differ between the detectors; this is not an architecture-only comparison.
- CPU inference used the official released weights with strict loading and verified hashes.

Run configuration: `configs/pilot.json`. Local inputs and preparation logs are
under `data/pilot-plan`, `data/pilot-frames` and `data/pilot-faces`. The complete
private run is `runs/pilot-001`, including `report.html`, individual scores, frozen
thresholds, environment versions, configuration, file hashes and code hashes.
The run was executed before the setup changes were committed, so its provenance
honestly records a dirty working tree alongside the installed package source hashes.

Next: audit training/source identities and choose the larger study protocol before
scoring a fresh evaluation cohort. Do not expand or replace pilot samples based
on these observed detector scores.
