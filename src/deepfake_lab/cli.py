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
    report = sub.add_parser("analyze", help="Rebuild analysis from an existing run")
    report.add_argument("run_directory")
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
        else:
            analyze(args.run_directory)
            print("Analysis rebuilt")
    except (ValueError, RuntimeError, OSError, ImportError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return_code = 1
        sys.exit(return_code)
