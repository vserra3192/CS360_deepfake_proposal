# Research milestones

1. **Foundation (implemented):** installable CLI, synthetic demo, manifests,
   transforms, inference interface, paired analysis, reports, tests and CI config.
2. **Data access:** request the approved dataset; record terms and source metadata.
   Assemble and audit independent validation/test groups and sample counts.
3. **Models:** verify two available checkpoints, upstream preprocessing and training
   overlap; implement adapters; compare against upstream reference inference.
4. **Pilot:** extract a small balanced subset, inspect images and score distributions,
   resolve failures and estimate full-run compute/storage cost.
5. **Study:** freeze manifests/config/environment, collect original and edited scores,
   review exclusions, regenerate tables/charts and examine grouped uncertainty.
6. **Write-up:** explain limitations, per-method coverage and null findings. Keep
   licensed media private; share code and permitted aggregate outputs separately.

Potential later extensions: per-method stratified reports, external Celeb-DF
evaluation, model batching, cached transforms and a shared cross-detector cohort.
Blur, combined edits, video-codec experiments and human realism studies require a
separate protocol decision and are not part of the initial implementation.
