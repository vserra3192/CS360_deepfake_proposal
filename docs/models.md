# Integrating real detectors

The scaffold does not claim that generic ImageNet Xception or EfficientNet weights
detect deepfakes. Select **deepfake-trained** checkpoints, verify the exact
architecture and preprocessing, and audit their training data before naming the
final two detectors. MesoInception is an alternative, not an extra required model.

Install each model's dependencies in the experiment environment and record their
versions (`python -m pip freeze > runs/pilot-001/environment.txt`). Follow the
upstream checkpoint's license, loader and inference implementation. For PyTorch
state dictionaries, see the official [saving/loading guide](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html).
Checkpoint formats and class conventions vary; there is no universal loader.

1. Create an importable Python package such as `project_detectors` and install it
   into the environment. Start from `examples/detector_adapter.py`.
2. Implement a constructor that loads the chosen architecture/checkpoint, verifies
   its hash, fixes seeds as needed and enters evaluation mode. Implement
   `predict(image)` accepting a PIL RGB image and returning a scalar **P(fake)**.
   Setup failures must raise; never substitute synthetic scores. Per-image
   failures are recorded and exclude the video from the matched test cohort.
3. Match input size, interpolation, RGB/BGR order, normalization, face handling,
   output activation and fake-class index to the original implementation. Disable
   random test augmentation unless a fixed, documented protocol requires it.
4. Configure `adapter` as `project_detectors.xception:Detector` and pass constructor
   parameters through `kwargs`. The config can list multiple independent adapters.
5. Fill `checkpoint_sha256`, `training_data`, `preprocessing`, and `overlap_audit`.
   These are required audit records, not automated proof of no overlap. The adapter
   should independently compare the actual checkpoint hash against its expected
   value; the example includes this check. Record the checkpoint URL, upstream
   revision, license and all known train/validation identities in the audit.
6. Compare a small reference batch with upstream inference before running the pilot.
   Check deterministic repeatability, class polarity and numerical agreement.

The experiment transforms the original decoded image first; the adapter then
applies model preprocessing. Resizing back to the model's fixed input size belongs
inside the adapter. JPEG uses Pillow quality 95/75/50/25 with 4:2:0 subsampling;
resizing uses Lanczos at 75/50/25 percent. All settings are identical across labels.

Choose and document face handling explicitly: running face detection separately
on edited frames measures the whole deployed pipeline, including face-detection
failures; reusing baseline crop coordinates isolates more of the classifier effect.
The provided adapter interface supports per-image processing. Reusing baseline
coordinates requires your adapter/preparation code to supply that mapping or a
separately documented pre-cropped experiment. No face detector is bundled.

Config files can import Python adapters and should be treated as trusted code.
No model checkpoint was downloaded or validated while building this foundation.
