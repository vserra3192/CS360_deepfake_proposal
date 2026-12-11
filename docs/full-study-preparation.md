# Full-study preparation — December 10, 2026

**December 11 update:** the full experiment completed and passed validation. See
[results and validation](full-study-results.md). The preparation notes below record
the state before that run.

The selection and analysis policy are frozen before fresh evaluation inference.
All 240 selected videos are downloaded and pass full video decoding and hash
checks (446,602,987 bytes; all H.264). The aggregate audit found zero source overlap
or exact-file duplicates across calibration/evaluation or with the pilot.
See [media audit](cohort-audit.json). Extraction, face alignment, visual review and numerical calibration are now complete.
See [current preparation results and remaining decision](preparation-and-calibration.md)
for exclusions, thresholds and the completed final evaluation eligibility lock.
The scope stays c23 videos → ten frames/video → original aligned 256-pixel crops
→ independent JPEG/resize edits. See [presentation wording](presentation-notes.md).

## Threshold selection

`midpoint-v2` maximizes balanced accuracy on baseline calibration only, using gap
midpoints rather than choosing the weakest calibration fake's score in a perfect
separation gap. For example, a highest real score of 0.51 and lowest fake score of
0.97 give 0.74, rather than 0.97. This is a declared choice within a tied calibration
interval; it does not guarantee improved evaluation results.

Ties among candidates choose closest to 0.5, then larger. Exact integer error
counts avoid numerical ties caused by rate arithmetic. Score >= threshold means
fake. Frame and mean-video scores get separate thresholds per detector, unchanged
across conditions. Tests cover ties, imbalanced classes, extreme/invalid scores,
adjacent floating-point scores, and immunity to changed evaluation/edited
calibration scores. Old pilot reanalysis retains its original `observed-v1` rule.

**The rule and numerical thresholds are finalized; see the [calibration audit](calibration-audit.json).** Never copy the pilot's numerical thresholds or
choose a rule based on the fresh evaluation performance. The calibration-only command reads baseline validation images only. The full-study
runner requires its frozen artifact and verifies hashes of calibration images,
metadata and model settings before evaluation inference; it never recalibrates.

## Fresh cohort

Seed 361; official test split; exclude all six pilot pairs (including pilot
calibration), every official train/validation source, and every source component
connected to them. Build connected components across all 1,000 sequences using
both the official manipulation pairs and the original YouTube mapping.

- 62 eligible pairs in 61 connected source groups remain.
- Calibration: 40 videos (20 real, 10 Deepfakes, 10 Face2Face), 10 source groups.
- Evaluation: 200 videos (100 real, 50 Deepfakes, 50 Face2Face), 49 source groups.
- Two unused eligible pairs remain reserved; no score-driven replacements.

One evaluation component contains two pairs; all its frames/videos travel together
in bootstrap samples. Source-video separation does not establish person-identity
separation. No fresh evaluation detector scores have been examined.

`configs/full-study.cohort-lock.json` commits to metadata hashes, counts, exclusions
and a portable cohort SHA-256. Detailed identities/media remain ignored locally in
`data/fresh-plan/`. Absolute data paths are excluded from the portable commitment.
`configs/full-study.json` freezes detectors, checkpoint hashes, conditions, seed,
bootstrap count, preprocessing and threshold policy.

To reproduce selection, from the repo root after installation:

```bash
deepfake-lab fetch-splits
deepfake-lab fetch-sources
# Recreate the historical pilot selection only if its directory does not exist:
deepfake-lab plan-ffpp --output data/pilot-plan
# Create the fresh selection only if its directory does not exist:
deepfake-lab plan-fresh --output data/fresh-plan
```

Compare the generated portable cohort hash against the committed lock before
inference. Selection directories refuse overwrites. The pilot exclusion file's
hash must match the lock; generating the default pilot selection is sufficient.
Do not infer restricted data access from GitHub access: each collaborator must
follow the dataset access terms.

## Original preparation sequence (current status above)

1. Finish extraction/alignment coverage checks. Inspect
   face crops and report exclusions; do not silently replace hard examples.
2. Score baseline calibration with the frozen rule and retain its numerical
   thresholds. Separate video/frame thresholds are fixed across all test edits.
3. Choose the claim supported by the checkpoint audit: descriptive paired
   robustness of fixed released weights is supportable with disclosure; a
   certified unseen-data generalization claim is not currently supportable.
4. Run the locked config from a clean commit, retain all provenance/failure logs,
   and report actual complete-case counts and connected source groups.

The unresolved checkpoint history is documented evidence, not a successful
independence check. See [audit findings](provenance-audit.md).

Prepare the frozen videos (media are local; no evaluation inference yet):

```bash
deepfake-lab extract --manifest data/fresh-plan/videos.csv --frames 10 \
  --output data/fresh-frames
deepfake-lab align --manifest data/fresh-frames/manifest.csv \
  --output data/fresh-faces
```

After extraction and alignment have passed coverage and visual checks:

```bash
deepfake-lab calibrate --manifest data/fresh-faces/manifest.csv \
  --config configs/full-study.json --output runs/full-calibration
# Only after reviewing calibration completeness and the provenance limitation:
deepfake-lab run --manifest data/fresh-faces/manifest.ready.csv \
  --config configs/full-study.json --output runs/full-study-001
```

Calibration must succeed for every baseline calibration frame before its artifact
is written. Output directories refuse overwrites. Evaluation cannot start without
the frozen artifact. Prepared input must preserve the committed video order,
identity, labels, source grouping and relative source paths; full-study inference
rejects a changed cohort instead of silently using it. Calibration provenance
fingerprints exclude evaluation image contents: no evaluation image is opened by
the calibration-only command. The full run snapshots the frozen artifact for
reproducible later analysis.
