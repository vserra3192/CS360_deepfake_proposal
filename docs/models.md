# Installed pretrained detectors

The project now provides `deepfake_lab.pretrained:DeepfakeBenchDetector` for
**Xception** and **EfficientNet-B4** using the official
[DeepfakeBench v1.0.1 detector release](https://github.com/SCLBD/DeepfakeBench/releases/tag/v1.0.1).
These are trained detector checkpoints, not the ImageNet backbone downloads.

| Model | Asset | SHA-256 |
| --- | --- | --- |
| Xception | xception_best.pth | dd61186f9ac8e99aae85982cae338b555dfaeef042f6b699e5a55cae3998ba47 |
| EfficientNet-B4 | effnb4_best.pth | 74cbd82d7be1bf5e6adec717824274a95b4509b02e1e78401608d32b3cbeaf0f |
| Alignment | shape_predictor_81_face_landmarks.dat (v1.0.0) | 8cae4375589dd915d9a0a881101bed1bbb4e9887e35e63b024388f1ca25ff869 |

`deepfake-lab fetch-weights` downloads and verifies these files in
`weights/deepfakebench/`. Hashes were recorded from the official release assets
on December 10, 2026; they detect subsequent changes, not an independent publisher
signature. Inference rechecks hashes and strictly loads every checkpoint key.
PyTorch uses `weights_only=True`, evaluation mode and inference mode.

## Architecture and input conventions

Selected upstream source is included at revision
`f188b1c105465e2e5377eb536a95022ae0e4522d`, with attribution and license in
`src/deepfake_lab/vendor/deepfakebench/`. Only registry wiring and the equivalent
landmark-array conversion were changed. Architecture layers and computations remain
upstream. EfficientNet uses `efficientnet-pytorch==0.7.1`, including the upstream
custom input stem and classification head; torchvision's B4 is not interchangeable.

The original frame is aligned once using the largest dlib face and upstream five
points from the 81-landmark predictor. Output is a 256 × 256 PNG with scale 1.3.
Experimental JPEG/resizing is applied **after** alignment. The detector then uses
RGB, OpenCV cubic resizing to 256 × 256, tensor conversion to [0,1], and mean/std
[0.5,0.5,0.5]. Softmax class index 1 is fake. No random test augmentation is used.

This is a fixed-face-crop experiment. It does not measure the effect of edits on
face detection, and resize percentages refer to the 256-pixel crop. Alignment
failures and video exclusions are retained in local preparation logs.

## Training provenance and limits

The [release-tag Xception config](https://github.com/SCLBD/DeepfakeBench/blob/v1.0.1/training/config/detector/xception.yaml)
lists FaceForensics++ training; the
[release-tag B4 config](https://github.com/SCLBD/DeepfakeBench/blob/v1.0.1/training/config/detector/efficientnetb4.yaml)
lists FF-NT (NeuralTextures). Both specify c23 and 256-pixel inputs. The release
provides state dictionaries, not an independently verifiable per-checkpoint list
of training identities. Config files document intended settings but do not prove
exact checkpoint history. Do not describe both as identically trained.

The pilot conservatively excludes all official FF++ training and validation IDs
and partitions official test pairs into disjoint calibration/evaluation groups.
Grouping follows official source pairs; that historical selection did not audit original YouTube relationships. The fresh
cohort now does: see [provenance audit](provenance-audit.md). Checkpoint independence
remains unverified because upstream can select checkpoints on official test
performance. Do not claim a certified unseen-data benchmark or architecture-only
comparison.

## Verification and extension

Both weights load strictly and produce deterministic finite CPU probabilities.
`scripts/verify_pretrained.py` compares the adapter against upstream network
forward calls on baseline, JPEG-25 and resize-25 face images. See validation.md.

For other detectors, the generic `module:Class` interface and
`configs/research.example.json` remain available. Implement `predict(PIL RGB)`
returning P(fake), record training/checkpoint/preprocessing provenance, and verify
against the upstream implementation before adding a detector to a study.
