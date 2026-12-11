# Simple figures and tables

These assets summarize the validated full-study run. **Video-level results:**
192 evaluation videos (96 real / 96 fake) from 48 source groups. Each video score
is the mean of ten frame scores. Both detectors use separately calibrated, fixed
thresholds. No videos were lost during inference.

| Asset | PNG for slides | Vector PDF |
|---|---|---|
| AUC with 95% uncertainty intervals | [PNG](01_auc.png) | [PDF](01_auc.pdf) |
| Missed fakes and false alarms | [PNG](02_error_counts.png) | [PDF](02_error_counts.pdf) |
| Complete results table | [PNG](03_results_table.png) | [PDF](03_results_table.pdf) |
| Cohort and exclusion table | [PNG](04_cohort_table.png) | [PDF](04_cohort_table.pdf) |

[Editable tables](tables.md) · [Aggregate source values](source-summary.json) ·
[Validation and interpretation](../full-study-results.md)

## Suggested captions

**Figure 1.** Video-level AUC across baseline, JPEG-quality and resize conditions.
Points show AUC; bars show 95% percentile intervals from 1,000 bootstrap draws of
connected source groups. The AUC axis is zoomed to make differences legible.
Higher is better; 0.5 indicates chance-level ranking. Overlapping marginal intervals
are not a test of paired changes; paired-difference intervals are in the source data.

**Figure 2.** Error counts at frozen video thresholds: Xception 0.7414323411881925
and EfficientNet-B4 0.9004228681325912. Left: fake videos incorrectly classified as
real (out of 96). Right: real videos incorrectly classified as fake (out of 96).
Counts are descriptive; the source data include error-rate uncertainty intervals.

**Table 1.** Complete video-level results. AUC is rounded to four decimals; missed
fakes and false alarms are exact counts. These operating points were selected on
38 separate calibration videos, not on the evaluation cohort.

**Table 2.** Selection and attrition. Subtract the six alignment-failure exclusions
and four visual-review exclusions from 240 selected videos to obtain 230 retained
videos: 38 calibration plus 192 evaluation. Frame-slot counts include the six failed alignments and otherwise usable
frames removed by the whole-video rule; retained slots each have an aligned crop. No replacement videos were selected.

## Scope notes for the presentation

Edits apply to already aligned 256 × 256 face crops extracted from c23 videos.
Resize percentages refer to each dimension: 75%, 50%, 25% correspond to 192, 128,
64 pixels before the detector resizes its input back to 256 pixels. JPEG numbers
are quality settings, not compression percentages. Conditions are independent edits
of the same original crop, not cumulative edits.

These results do not measure whole-video recompression or finding faces after
degradation. Intervals condition on fixed calibration thresholds and are not
adjusted for multiple comparisons. The checkpoint audit cannot rule out upstream
test-based model selection; avoid claiming independently unseen-data performance.

## Recreate the assets

The plotting script reads only aggregate values and needs Matplotlib and NumPy.
Use a separate plotting environment so the recorded inference environment stays
unchanged. Run from the repository root:

```bash
python scripts/make_study_figures.py
```

Generated with Matplotlib 3.11.2 and NumPy 2.3.5. It writes PNG/PDF figures and
Markdown tables into this directory. The original experiment outputs are untouched.

![AUC with uncertainty intervals](01_auc.png)

![Missed fakes and false alarms](02_error_counts.png)
