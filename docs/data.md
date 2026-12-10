# Data and manifests

Request [FaceForensics++](https://github.com/ondyari/FaceForensics) through the
official access process and use its provided download instructions after approval.
[Celeb-DF v2](https://github.com/yuezunli/celeb-deepfakeforensics) is the proposed
backup or external evaluation dataset. Victor submitted the official request and received approval on December 10, 2026.
Anwit must agree to the dataset terms before accessing shared media. Keep licensed
media, the approval email, download script and weights out of Git.

The project consumes explicit CSV manifests instead of guessing labels from
filenames. See `examples/manifest.csv`; its paths are illustrative, not real data.

| Column | Meaning |
| --- | --- |
| `sample_id` | Unique row/frame identity (for extraction, one unique ID per video) |
| `video_id` | Globally unique video identity, shared by all its frames |
| `source_group` | Connected component of related original/manipulated videos |
| `path` | Image/video path, absolute or relative to this CSV |
| `label` | 0 real; 1 fake |
| `split` | validation or test |
| `method` | original or the manipulation method |

Include dataset prefixes in identities if combining datasets. When a manipulation
uses two source videos, both sources and all connected derivatives belong to the
same source group. Do not merely use the fake's filename as a group. Consult the
dataset metadata to build connected components before splitting. The validator
rejects split leakage in declared groups, duplicate sample IDs/paths and
inconsistent video labels. It cannot infer undeclared relationships or detect
every identity-level overlap: those require an explicit audit.

Keep a selection log: dataset release, download/compression variant, source
relationships, exclusions, seed, identities and manipulation counts. Prefer the
least compressed available input and record its existing compression. Never call
an already compressed input an uncompressed original. Select test videos without
looking at detector scores; balance 100 real and 100 fake test videos across two
methods where feasible. Validation is additional and must also have both classes.
Exclude known training-overlap components before finalizing manifests.

FFmpeg is a separate system dependency (`brew install ffmpeg` on macOS). Extraction
samples ten evenly spaced bin-center timestamps over each video's duration and
writes PNG images. Very short videos may produce repeated decoded frames; inspect
the pilot for duplicates and record exclusions. Failed extraction of any requested
frame excludes that video's entire frame set and causes a nonzero exit. Review
`extraction_failures.csv`; the command never silently turns failed videos into a
smaller nominal study. Do not rerun into the same output directory.

Extraction produces full frames. Run `deepfake-lab align` next to produce fixed
256-pixel face crops using the implemented DeepfakeBench alignment. The pilot
configuration requires the alignment marker in its input manifest (see models.md).

## Reproducing the selected pilot

`fetch-splits` downloads and hash-checks public train/val/test lists at pinned
FaceForensics revision `b952e41cba017eb37593c39e12bd884a934791e1`.
`plan-ffpp` selects six disjoint source pairs from the official test list with seed
360, then partitions them into two calibration pairs and four evaluation pairs.
It never uses official training or validation identities. For every pair, it selects
two originals and two fakes, balanced between Deepfakes and Face2Face.

The default is c23 for a small first download. Use `--compression raw` in a fresh
plan for a larger losslessly encoded baseline experiment. Do not compare runs
across baseline compression variants without documenting the change.

The approved downloader's `--num_videos` option takes the first videos in its file
list; it does not select our held-out pairs. The `download-ffpp` wrapper therefore
uses the approved local script's EU2 settings and download function for precisely
the paths in the frozen manifest. It switches the same server to HTTPS, keeps
partial files outside the public repository, and records completed hashes. It does
not contain or distribute the approval-only script URL. Run it only after approval
and after accepting the dataset terms through the official request process.

Dataset files and original/manipulated video pair IDs remain under gitignored
`data/`. Public experiment notes report aggregate results, not media or access links.
The public README contains the complete command sequence.

## Fresh full-study cohort

The frozen selection is documented in [full-study-preparation.md](full-study-preparation.md).
Use `plan-fresh`, not another unfiltered pilot selection: it excludes all pilot
sources and groups shared original YouTube sources across official splits.
The public lock commits to 40 calibration and 200 evaluation videos, without
publishing restricted media or individual detector results.

On Victor's Mac, cloud offloading in Documents caused `Errno 60` while reading
checkpoint, dataset and Python dependency files, including newly downloaded videos. Local asset
storage is verified outside synced Documents at
`~/Library/Caches/CS360_deepfake_proposal/`; repository paths point there through
ignored symbolic links. `.venv` also links to a rebuilt local environment using
the recorded dependency versions. Original asset and environment folders are
preserved as cloud backups.
File presence alone is insufficient: rerun the integrity audit before inference.
Never infer a successful read from a filename or an apparent file size.

The reproducible integrity check is:

```bash
PYTHONPATH=src python scripts/audit_fresh_cohort.py
```

It checks the frozen video metadata, original-source separation, local download
hashes, full video decoding, exact duplicate overlap, and all three model/predictor
hashes. Private per-video audit records stay in `data/fresh-plan/`; the public
aggregate record is `docs/cohort-audit.json` when the complete check succeeds.
