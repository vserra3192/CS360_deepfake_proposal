# Scope wording for the presentation

Our study measures how fixed pretrained deepfake detectors respond to JPEG and
resolution edits applied to already aligned 256 × 256 face crops extracted from
FaceForensics++ c23-compressed videos. The baseline already contains c23 video
compression. Each edit starts independently from the baseline face crop.

**We should not describe its results as evidence about recompressing entire
videos or finding faces in degraded footage.** Face detection/alignment happens
before degradation; after an edit, the classifier resizes its input to 256 pixels.

Use “robustness to additional edits on aligned face crops.” We are retaining c23,
not switching this study to the dataset's raw baseline.

Distinguish the exploratory pilot from the fresh cohort. The latter is fresh to
our project and separated by original-source relationships, but upstream use of
test data for checkpoint selection cannot be ruled out. These are comparisons of
two released detector systems, not isolated comparisons of network architectures.
