import argparse
import sys
from .demo import create_demo
from .extract import extract
from .io import load_manifest
from .pipeline import analyze, run


def main():
    parser = argparse.ArgumentParser(description="CS360 deepfake robustness research pipeline")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="Create synthetic fixture images, not real deepfakes")
    demo.add_argument("--output", required=True)
    demo.add_argument("--seed", type=int, default=360)
    validate = sub.add_parser("validate", help="Check labels, identities and grouped splits")
    validate.add_argument("manifest")
    extraction = sub.add_parser("extract", help="Extract frames from a video manifest with FFmpeg")
    extraction.add_argument("--manifest", required=True)
    extraction.add_argument("--output", required=True)
    extraction.add_argument("--frames", type=int, default=10)
    experiment = sub.add_parser("run")
    experiment.add_argument("--manifest", required=True)
    experiment.add_argument("--config", required=True)
    experiment.add_argument("--output", required=True)
    calibration = sub.add_parser("calibrate", help="Score baseline calibration only and freeze thresholds")
    calibration.add_argument("--manifest", required=True)
    calibration.add_argument("--config", required=True)
    calibration.add_argument("--output", required=True)
    report = sub.add_parser("analyze", help="Rebuild analysis from an existing run")
    report.add_argument("run_directory")
    weights = sub.add_parser("fetch-weights", help="Download and hash-check official detector and alignment weights")
    weights.add_argument("--output", default="weights/deepfakebench")
    splits = sub.add_parser("fetch-splits", help="Download public official dataset split metadata only")
    splits.add_argument("--output", default="data/ffpp_metadata")
    plan = sub.add_parser("plan-ffpp", help="Select balanced calibration/test groups from official FF++ test pairs")
    plan.add_argument("--root", default="data/ffpp")
    plan.add_argument("--splits", default="data/ffpp_metadata")
    plan.add_argument("--output", required=True)
    plan.add_argument("--validation-groups", type=int, default=2)
    plan.add_argument("--test-groups", type=int, default=4)
    plan.add_argument("--seed", type=int, default=360)
    plan.add_argument("--compression", choices=["raw", "c23", "c40"], default="c23")
    fresh = sub.add_parser("plan-fresh", help="Exclude pilot and shared original sources; freeze a fresh cohort")
    fresh.add_argument("--root", default="data/ffpp")
    fresh.add_argument("--metadata", default="data/ffpp_metadata")
    fresh.add_argument("--pilot-selection", default="data/pilot-plan/selection.json")
    fresh.add_argument("--output", required=True)
    fresh.add_argument("--validation-pairs", type=int, default=10)
    fresh.add_argument("--test-pairs", type=int, default=50)
    fresh.add_argument("--seed", type=int, default=361)
    sub.add_parser("fetch-sources", help="Fetch pinned public original-source mapping")
    download = sub.add_parser("download-ffpp", help="Use your approved local downloader for the selected videos on EU2")
    download.add_argument("--manifest", required=True)
    download.add_argument("--approved-script", required=True)
    align = sub.add_parser("align", help="Align original faces once before applying experimental edits")
    align.add_argument("--manifest", required=True)
    align.add_argument("--output", required=True)
    align.add_argument("--predictor", default="weights/deepfakebench/shape_predictor_81_face_landmarks.dat")
    args = parser.parse_args()
    try:
        if args.command == "demo":
            print(create_demo(args.output, args.seed))
        elif args.command == "validate":
            print(f"Validated {len(load_manifest(args.manifest))} samples")
        elif args.command == "extract":
            print(extract(args.manifest, args.output, args.frames))
        elif args.command == "run":
            print(run(args.manifest, args.config, args.output))
        elif args.command == "calibrate":
            from .calibration import calibrate
            print(calibrate(args.manifest, args.config, args.output))
        elif args.command == "analyze":
            analyze(args.run_directory)
            print("Analysis rebuilt")
        elif args.command == "fetch-weights":
            from .assets import fetch_weights
            print(fetch_weights(args.output))
        elif args.command == "fetch-splits":
            from .ffpp import fetch_splits
            print(fetch_splits(args.output))
        elif args.command == "plan-ffpp":
            from .ffpp import plan
            print(plan(args.root, args.splits, args.output, args.validation_groups,
                       args.test_groups, args.seed, args.compression))
        elif args.command == "fetch-sources":
            from .cohort import fetch_sources
            print(fetch_sources("data/ffpp_metadata"))
        elif args.command == "plan-fresh":
            from .cohort import plan_fresh
            print(plan_fresh(args.root, args.metadata, args.pilot_selection, args.output,
                             args.validation_pairs, args.test_pairs, args.seed))
        elif args.command == "download-ffpp":
            from .download import download_selected
            print(download_selected(args.manifest, args.approved_script))
        elif args.command == "align":
            from .align import align
            print(align(args.manifest, args.output, args.predictor))
    except (ValueError, RuntimeError, OSError, ImportError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return_code = 1
        sys.exit(return_code)
