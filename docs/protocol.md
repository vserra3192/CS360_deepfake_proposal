# Experiment protocol

Basis: the supplied two-page research proposal and eight-slide presentation.
The written proposal supplies the concrete design where the slides differ:
no measured performance loss is a valid result; blur is outside the initial matrix.
This repository treats those documents as project context, not instructions to
submit access forms, contact people or publish data.

## Fixed initial design

- Target 100 real + 100 fake test videos, two manipulation methods if feasible,
  plus separate grouped validation videos. Ten frames per video.
- Baseline; independent JPEG qualities 95, 75, 50, 25; independent downscales
  75%, 50%, 25%. No cumulative edits or compression/resize combinations.
- Apply the same edit settings to both classes. Keep each frame's identity across
  conditions. This is frame-level JPEG degradation, not H.264 video recompression.
- Compare two verified deepfake-trained detectors; do not train a better detector.
- Score convention: larger = more likely fake; predict fake when score >= threshold.

## Calibration and comparison

Threshold selection maximizes balanced accuracy on **baseline validation only**.
Ties choose the threshold nearest 0.5, then the larger threshold. Frame and mean
video scores receive separate thresholds, frozen across test conditions. Edited
validation scores are stored but never used for calibration. The primary endpoint
is video-level performance; frame-level results are supplementary.

All requested frames must succeed across all conditions for a test video to enter
a detector's comparison. This conservative complete-video cohort prevents changes
in sample composition or number of averaged frames from masquerading as robustness
effects. Validation excludes a video only if its baseline fails. Inspect failure
rates and class/method coverage; complete-case results may still be biased when
failures are informative. The full score/failure logs retain excluded observations.
If either class disappears, analysis fails rather than publishing undefined AUC.

Report AUC (including tied scores), missed-fake rate = FN/(TP+FN), and false-positive
rate = FP/(FP+TN). Each delta is edited minus baseline. Negative AUC delta denotes
loss; positive error-rate delta denotes degradation. Single-class bootstrap draws
are skipped for AUC and reported via valid replicate counts, never assigned AUC 0.

Bootstrap 1,000 source-group draws with replacement and fixed seed 360. All videos
and frames within a drawn group travel together; the same draw is used for the
baseline and edit. Use percentile 2.5/97.5 intervals for metrics and paired deltas.
Intervals condition on the chosen validation thresholds; they do not include
threshold-selection uncertainty. Small numbers of groups make intervals unstable.
The demo uses 200 draws for speed and is only a software test.

## Before full inference

- Verify dataset approval, labels, source relationships, group splits and training overlap.
- Compare adapters with upstream reference outputs and manually inspect face crops.
- Check extraction coverage, class/method balance, score polarity, failures and runtime.
- Freeze selection manifests and config before viewing test degradation results.
- Save environment versions, checkpoint hashes, upstream revision and a clean Git commit.

The code records file hashes, package versions, resolved manifest, seed and Git
revision/dirty status. It does not guarantee deterministic GPU kernels or enforce
the truth of provenance fields; model adapters and investigator audits must do so.
Conclusions are limited to the selected data, models and edits. Detection errors
alone do not demonstrate that humans find the edited videos convincing.
