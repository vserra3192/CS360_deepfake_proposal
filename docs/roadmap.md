# Research milestones

1. **Foundation (complete):** CLI, manifests, transforms, metrics, grouped bootstrap,
   reports, failure logs, tests and CI configuration.
2. **Dataset access (approved):** Victor received FF++ approval December 10, 2026.
   Selected pilot videos are downloaded locally; Anwit must follow the dataset terms.
3. **Detector integration (implemented):** official Xception and EfficientNet-B4
   weights, hash verification, upstream architectures, fixed face alignment and
   numerical comparison with upstream network inference.
4. **First pilot:** see pilot-results.md for the completed run, sample coverage and
   limitations. Inputs/configs and individual results remain local.
5. **Full study (pending):** independently audit checkpoint training identities and
   source relationships; expand sample size; freeze manifests and environment;
   repeat the predeclared comparison without tuning test thresholds.
6. **Write-up (pending):** interpret method coverage, failures, uncertainty and null
   findings. Share only code and permitted aggregate outputs in the shared repository.

Later options include per-method reports, Celeb-DF external evaluation, model
batching, cached transforms, a shared cross-detector cohort and raw-baseline runs.
Blur, combined edits, video-codec experiments and human realism studies require
separate protocol decisions.
