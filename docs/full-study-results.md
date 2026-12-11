# Full-study results and validation — December 11, 2026

**PASS: `runs/full-study-001` completed the frozen experiment correctly.**
The run records clean commit `df6e97d350e8c0bb3ddb5e4ab6ba0c0e3e0ac199`.
Its start timestamp is December 10 at 10:30 p.m. America/New_York; output files
completed the following morning. Validation did not rerun model inference or
modify the original run.

## Coverage and provenance

- All 36,800 expected frame predictions are present exactly once: 2,300 crops ×
  two detectors × eight conditions. All scores are finite probabilities.
- The final evaluation contains 192 videos (96 real, 47 Deepfakes, 49 Face2Face)
  in 48 connected source groups; calibration contains 38 separate videos.
- Zero inference failures and zero additional video exclusions. All score-row
  labels, splits, source groups and methods match the frozen manifest.
- All 2,300 image hashes, both checkpoint hashes, 23 installed/source code hashes,
  eight recorded package versions, config and manifest hashes matched.
- The frozen threshold artifact is unchanged. All 760 baseline calibration scores
  match the original calibration scores exactly, and the thresholds were not retuned.

## Metric verification

An independent pairwise real-versus-fake AUC calculation, direct error counting,
and independent ten-frame arithmetic means reproduced every reported point metric
across all 32 detector/condition/level summary rows (maximum difference: zero).
Reanalysis in a temporary directory then reproduced these six outputs byte-for-byte:
`summary.csv`, `video_scores.csv`, `thresholds.json`, `excluded_videos.csv`,
`report.html` and `auc.svg`. This includes the 1,000-draw paired source-group bootstrap
intervals. There are 3,072 evaluation video-condition scores.

The [machine-readable audit](full-study-validation.json) records artifact hashes
and validation counts. Reproduction checks consistency of the implemented analysis;
it is not a second independent implementation of the bootstrap procedure.

## Video-level results

[Download simple figures and tables](figures/README.md) as PNG/PDF, with editable Markdown tables.

Missed fakes are counts out of **96 fake videos**. False positives, also recorded
below, are real videos labeled fake out of **96 real videos**. These use the frozen
mean-video thresholds: Xception 0.7414323411881925; B4 0.9004228681325912.

| Condition | Xception AUC | Xception missed fakes | Xception false positives | B4 AUC | B4 missed fakes | B4 false positives |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0.9964 | 2 | 8 | 0.9877 | 13 | 0 |
| jpeg_95 | 0.9950 | 1 | 10 | 0.9859 | 14 | 0 |
| jpeg_75 | 0.9923 | 3 | 12 | 0.9816 | 20 | 0 |
| jpeg_50 | 0.9872 | 3 | 10 | 0.9757 | 25 | 0 |
| jpeg_25 | 0.9661 | 11 | 7 | 0.9544 | 40 | 1 |
| resize_75 | 0.9957 | 3 | 7 | 0.9885 | 18 | 0 |
| resize_50 | 0.9934 | 5 | 4 | 0.9813 | 31 | 0 |
| resize_25 | 0.9468 | 8 | 17 | 0.9250 | 23 | 11 |

Both detectors lose ranking performance under the strongest JPEG and resize edits.
For JPEG-25 and resize-25, each detector's paired 95% AUC-change interval lies below
zero. These are individual percentile intervals, not simultaneous intervals adjusted
for all comparisons. Mild edits and missed-fake counts need not change monotonically:
AUC measures ranking across thresholds, while error counts use one fixed threshold.
B4's lower baseline false-positive count accompanies a higher missed-fake count;
that operating-point tradeoff should be shown alongside AUC.

## Scope and remaining work

The findings describe JPEG/resize edits on already aligned 256px face crops from
c23-compressed videos. They do not test whole-video recompression or face finding
after degradation. The confidence intervals condition on the chosen calibration
thresholds; they do not include uncertainty from reselecting thresholds. Source-group
separation does not establish person-identity separation. The checkpoint audit still
cannot rule out upstream test-based checkpoint selection, so these are descriptive
robustness findings for fixed released weights, not certified unseen-data performance.

No rerun is indicated by these validation checks. Remaining work is to finalize
publication/presentation tables and figures (including uncertainty and attrition),
write the methods/results/discussion, and have Victor and Anwit review the claims.
Data, weights, detailed predictions and contact sheets remain local and ignored.
