# Full-study tables

## Video-level results

| Condition | Xception AUC | Xception missed / 96 | Xception false alarms / 96 | B4 AUC | B4 missed / 96 | B4 false alarms / 96 |
|---|---|---|---|---|---|---|
| Baseline | 0.9964 | 2 | 8 | 0.9877 | 13 | 0 |
| JPEG quality 95 | 0.9950 | 1 | 10 | 0.9859 | 14 | 0 |
| JPEG quality 75 | 0.9923 | 3 | 12 | 0.9816 | 20 | 0 |
| JPEG quality 50 | 0.9872 | 3 | 10 | 0.9757 | 25 | 0 |
| JPEG quality 25 | 0.9661 | 11 | 7 | 0.9544 | 40 | 1 |
| Resize to 75% | 0.9957 | 3 | 7 | 0.9885 | 18 | 0 |
| Resize to 50% | 0.9934 | 5 | 4 | 0.9813 | 31 | 0 |
| Resize to 25% | 0.9468 | 8 | 17 | 0.9250 | 23 | 11 |

Missed fakes and false alarms each have denominator 96. AUC is rounded to four decimals.

## Cohort and attrition

| Stage / split | Videos | Real | Deepfakes | Face2Face | Frame slots |
|---|---|---|---|---|---|
| Original selection | 240 | 120 | 60 | 60 | 2,400 |
| Alignment exclusions | 6 | 2 | 4 | 0 | 60 |
| Visual-review exclusions | 4 | 2 | 1 | 1 | 40 |
| Final calibration | 38 | 20 | 8 | 10 | 380 |
| Final evaluation | 192 | 96 | 47 | 49 | 1,920 |

All exclusions occurred before evaluation scoring. Final retained total: 230 videos / 2,300 crops.
