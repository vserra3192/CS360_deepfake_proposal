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
The full study uses `midpoint-v2`: candidate thresholds are midpoints between
adjacent distinct calibration scores, plus 0 (all fake) and the next representable
float above 1 (all real). If a midpoint rounds to its lower endpoint, use the
upper endpoint. Minimize FN × number-real + FP × number-fake, exactly equivalent
to maximizing balanced accuracy. Among equal objectives choose the candidate
nearest 0.5, then the larger candidate. Frame and mean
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

## First real pilot: December 10, 2026

The operational pilot uses 24 approved FF++ c23 videos, balanced 12 real/12 fake.
Six official test pairs are selected with seed 360; two pairs supply calibration
(8 videos) and four supply evaluation (16 videos). All official train and val IDs
are excluded. Each pair contributes two originals and two fakes, one Deepfakes
and one Face2Face. The method-to-direction assignment alternates between pairs.
Selection happens before scoring and is saved in data/pilot-plan/selection.json.

Original extracted frames are first aligned to fixed 256-pixel face crops using
the upstream DeepfakeBench procedure. JPEG and resize edits start independently
from those crops; the model then resizes to its 256-pixel input. Thus resize scales
refer to the aligned crop, not the source video's dimensions. Face detection runs
once before edits. This pilot isolates classifier response to edits on aligned
faces rather than measuring the full face-detection pipeline under degradation.

The c23 baseline is already compressed; it is not an uncompressed control. The
real experiment remains a pilot until dataset coverage, source identities and
checkpoint history are audited at the intended study scale. Four evaluation
groups yield coarse error rates and unstable bootstrap intervals. Do not use the
pilot as the final result or tune test selection/thresholds after seeing scores.

## Frozen fresh cohort and threshold policy

See [full-study preparation](full-study-preparation.md) for the new cohort and
[provenance audit](provenance-audit.md) for the checkpoint limitations. The pilot
remains an exploratory result under `observed-v1`; do not relabel it as using the
new rule or reuse its numerical thresholds. Old saved runs without a policy retain
`observed-v1` on reanalysis. New runs record `midpoint-v2` unless explicitly set.

The statistical unit for fresh-cohort bootstrap is a connected component of both
manipulation-pair links and shared original YouTube sources, not merely a pair.
The primary endpoint is the paired video AUC change for each edit/model; error
rates use the baseline-calibrated threshold. Eight conditions include baseline;
intervals are descriptive, not multiplicity-adjusted hypothesis tests.
