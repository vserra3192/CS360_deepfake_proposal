# Data and checkpoint provenance audit — December 10, 2026

**Verdict:** data-source separation for the fresh cohort is verified at the original
YouTube source level. The released checkpoints are identified and reproducible,
but their independence from official FF++ test data is **not certified**. This is
a completed review of the available evidence, with an unresolved historical fact;
it is not a clean bill of health for an unseen-data benchmark.

## Dataset evidence and source separation

Victor has dataset approval; the author-supplied script is held locally and EU2 is
used over HTTPS. Approval correspondence, access URLs, the script and restricted
media are not published. A public code repository does not grant dataset access.

Official train/validation/test metadata are pinned to FaceForensics commit
`b952e41cba017eb37593c39e12bd884a934791e1`. Hashes are in
`configs/full-study.cohort-lock.json`. The
[official dataset documentation](https://github.com/ondyari/FaceForensics/blob/b952e41cba017eb37593c39e12bd884a934791e1/dataset/README.md)
and [conversion mapping](https://github.com/ondyari/FaceForensics/blob/b952e41cba017eb37593c39e12bd884a934791e1/dataset/conversion_dict.json)
relate numbered sequences to original YouTube videos and extraction indices.
All 1,000 split sequence IDs are uniquely covered by the mapping. Their source
and extraction-index entries also match all 1,000 corresponding records in the
approved extraction-metadata archive.

Connected components combine manipulation pairs with shared original YouTube
sources across **all three official splits**. Components touching official train,
validation, or any of the six pilot pairs are excluded. This leaves 62 eligible
pairs in 61 components: two fewer pairs than excluding the pilot alone. Exact
allocation freezes 10 calibration pairs and 50 evaluation pairs without breaking
any source component. The evaluation set has 49 independent source components.

This checks original-video relationships, not facial person identities across
unrelated uploads. It also cannot rule out copies absent from official metadata.
Selection uses no detector scores. All 240 selected videos passed full FFmpeg decoding; both detector hashes and the
alignment predictor hash match the pinned assets. The aggregate evidence is in
[cohort-audit.json](cohort-audit.json). Media hashes are local integrity commitments,
not publisher-signed checksums or proof of authenticity.

## Checkpoint identity and implementation

The [official v1.0.1 release](https://github.com/SCLBD/DeepfakeBench/releases/tag/v1.0.1)
supplies the detector assets. Exact SHA-256 hashes for both models and the v1.0.0
alignment predictor are recorded in [models.md](models.md) and the full-study
config. Loaders verify hashes, remove only the documented backbone key prefix,
and strictly load the state dictionary. They do not fall back to ImageNet weights.

Vendored architecture/alignment code is pinned to
`f188b1c105465e2e5377eb536a95022ae0e4522d`, with upstream attribution/license.
Upstream comparison and deterministic CPU checks are documented in
[validation.md](validation.md). Numerical agreement verifies the implementation,
not training history. Code and checkpoint provenance are separate questions.

## The unresolved upstream selection issue

The release-tag [Xception configuration](https://github.com/SCLBD/DeepfakeBench/blob/v1.0.1/training/config/detector/xception.yaml)
lists FF++ training; the [B4 configuration](https://github.com/SCLBD/DeepfakeBench/blob/v1.0.1/training/config/detector/efficientnetb4.yaml)
lists FF-NT training. Both use c23. These are repository defaults, **not recovered
configs from the exact released runs**. B4 even contains duplicate `save_ckpt`
settings with conflicting values; this reinforces that defaults do not establish
how its released weights were produced. Do not claim identical training or an
architecture-only comparison.

The release-tag code provides this evidence chain:

1. [Dataset rearrangement](https://github.com/SCLBD/DeepfakeBench/blob/v1.0.1/preprocessing/rearrange.py)
   maps official train/validation/test splits to those named dataset partitions.
2. [Training entry point](https://github.com/SCLBD/DeepfakeBench/blob/v1.0.1/training/train.py)
   constructs testing datasets in `test` mode during training.
3. [Dataset loader](https://github.com/SCLBD/DeepfakeBench/blob/v1.0.1/training/dataset/abstract_dataset.py)
   selects the partition using that mode.
4. [Trainer](https://github.com/SCLBD/DeepfakeBench/blob/v1.0.1/training/trainer/trainer.py#L312-L320)
   can save the best checkpoint when testing metrics improve. Saved checkpoint
   contents are model state dictionaries, not full run/selection histories.

Therefore upstream test-based model selection is possible. Neither the release
nor the inspected weights supplies a per-checkpoint identity manifest and selection
log sufficient to rule it out. This does **not** prove these exact checkpoints
used our selected examples, but it prevents certifying that they did not.

## Consequences and what would close the remaining gap

We can report paired robustness of these **fixed released detector systems** on
fresh-to-this-project aligned crops, with the limitation above. Pairing controls
sample composition across conditions; it does not erase upstream selection bias.
Absolute accuracy and generalization claims need particular caution.

For an independently unseen evaluation claim, obtain exact training/selection
manifests and logs for both assets from their authors, use checkpoints with
verifiable histories, or choose an external evaluation dataset demonstrably unused
in both training and model selection. No authors have been contacted on the user's
behalf. Questions to resolve: exact asset/run mapping; training and validation IDs;
checkpoint-selection split and metric; whether official FF++ test results influenced
selection, hyperparameters, or release choice.

Hashes of the six inspected upstream code/configuration files are committed in
`docs/provenance-source-hashes.json`. The local evidence archive is
`data/provenance-audit/`; the public repository keeps
only this review, public-source references, hashes and aggregate cohort counts.
