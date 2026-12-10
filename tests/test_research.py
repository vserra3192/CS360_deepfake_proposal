import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from deepfake_lab.demo import create_demo
from deepfake_lab.io import FIELDS, load_manifest, read_csv, write_csv, write_json
from deepfake_lab.metrics import aggregate_videos, auc, bootstrap, choose_threshold, metrics
from deepfake_lab.pipeline import analyze, run, validate_config
from deepfake_lab.transforms import CONDITIONS, transform


def observations():
    return [dict(label=label, score=score, source_group=f"g{index // 2}",
                 video_id=f"v{index}", sample_id=f"s{index}")
            for index, (label, score) in enumerate([(0, .1), (1, .9), (0, .3), (1, .7)])]


class MetricsTests(unittest.TestCase):
    def test_auc_known_cases_and_ties(self):
        self.assertEqual(auc([0, 1], [.1, .9]), 1)
        self.assertEqual(auc([0, 1], [.9, .1]), 0)
        self.assertEqual(auc([0, 1], [.5, .5]), .5)
        self.assertAlmostEqual(auc([0, 0, 1, 1], [.1, .5, .5, .9]), .875)
        self.assertIsNone(auc([1, 1], [.1, .9]))

    def test_auc_matches_pairwise_reference(self):
        rng = np.random.default_rng(11)
        for _ in range(30):
            scores = rng.integers(0, 5, 20)
            labels = np.array([0, 1] * 10)
            reference = np.mean([float(p > n) + .5 * float(p == n)
                                 for p in scores[labels == 1] for n in scores[labels == 0]])
            self.assertAlmostEqual(auc(labels, scores), reference)

    def test_threshold_and_error_denominators(self):
        rows = observations()
        threshold = choose_threshold(rows)
        self.assertEqual(threshold, .5)
        self.assertEqual(choose_threshold(rows, "observed-v1"), .7)
        self.assertEqual(metrics(rows, threshold)["missed_fake_rate"], 0)
        self.assertEqual(metrics(rows, .2)["false_positive_rate"], .5)
        self.assertEqual(metrics(rows, .8)["missed_fake_rate"], .5)
        with self.assertRaises(ValueError):
            choose_threshold([rows[0]])

    def test_video_averaging(self):
        rows = observations()
        rows[1] = dict(rows[0], score=.7, sample_id="second_frame")
        self.assertAlmostEqual(aggregate_videos(rows)[0]["score"], .4)

    def test_paired_bootstrap_deterministic_and_zero_baseline_delta(self):
        rows = observations()
        result = bootstrap(rows, rows, .5, 100, 360)
        self.assertEqual(result, bootstrap(rows, rows, .5, 100, 360))
        self.assertEqual(result["auc_delta_ci_low"], 0)
        self.assertEqual(result["auc_delta_ci_high"], 0)
        self.assertEqual(result["auc_bootstrap_valid"], 100)


class TransformTests(unittest.TestCase):
    def test_independent_edits_and_sizes(self):
        image = Image.fromarray(np.random.default_rng(10).integers(0, 255, (40, 80, 3), dtype=np.uint8))
        original = image.tobytes()
        for condition in CONDITIONS:
            edited = transform(image, condition)
            self.assertEqual(edited.mode, "RGB")
        self.assertEqual(transform(image, "resize_25").size, (20, 10))
        self.assertEqual(transform(image, "jpeg_25").size, image.size)
        self.assertEqual(transform(image, "baseline").tobytes(), original)
        self.assertEqual(image.tobytes(), original)
        with self.assertRaises(ValueError):
            transform(image, "jpeg_0")


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.manifest = create_demo(Path(self.temp.name) / "data")
        self.rows = read_csv(self.manifest)

    def test_valid_manifest(self):
        self.assertEqual(len(load_manifest(self.manifest)), 72)

    def test_group_leakage(self):
        test = next(r for r in self.rows if r["split"] == "test")
        test["source_group"] = self.rows[0]["source_group"]
        write_csv(self.manifest, self.rows, FIELDS)
        with self.assertRaisesRegex(ValueError, "leaks"):
            load_manifest(self.manifest)

    def test_duplicate_sample(self):
        self.rows[1]["sample_id"] = self.rows[0]["sample_id"]
        write_csv(self.manifest, self.rows, FIELDS)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            load_manifest(self.manifest)

    def test_video_metadata(self):
        self.rows[1]["label"] = "1"
        write_csv(self.manifest, self.rows, FIELDS)
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            load_manifest(self.manifest)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.manifest = create_demo(self.root / "data")
        self.config = self.root / "config.json"
        self.spec = {"purpose": "synthetic-smoke-test", "seed": 360, "bootstrap_iterations": 10,
                     "detectors": [{"name": "test-texture", "adapter": "synthetic"}]}
        write_json(self.config, self.spec)
        self.output = self.root / "run"

    def test_full_run_and_repeatable_analysis(self):
        run(self.manifest, self.config, self.output)
        scores = read_csv(self.output / "scores.csv")
        self.assertEqual(len(scores), 72 * 8)
        self.assertEqual(len(read_csv(self.output / "failures.csv")), 0)
        self.assertEqual(len(read_csv(self.output / "summary.csv")), 16)
        self.assertEqual(len(read_csv(self.output / "video_scores.csv")), 16 * 8)
        self.assertIn("NOT RESEARCH RESULTS", (self.output / "report.html").read_text())
        summary = (self.output / "summary.csv").read_bytes()
        analyze(self.output)
        self.assertEqual(summary, (self.output / "summary.csv").read_bytes())
        with self.assertRaises(FileExistsError):
            run(self.manifest, self.config, self.output)

    def test_corrupt_frame_excludes_whole_video_across_conditions(self):
        rows = load_manifest(self.manifest)
        sample = next(r for r in rows if r["split"] == "test")
        Path(sample["path"]).write_text("corrupt image")
        run(self.manifest, self.config, self.output)
        self.assertEqual(len(read_csv(self.output / "failures.csv")), 8)
        excluded = read_csv(self.output / "excluded_videos.csv")
        self.assertEqual(excluded[0]["video_id"], sample["video_id"])
        for row in read_csv(self.output / "summary.csv"):
            self.assertEqual(int(row["n"]), 15 if row["level"] == "video" else 45)

    def test_test_scores_cannot_change_threshold(self):
        run(self.manifest, self.config, self.output)
        original = (self.output / "thresholds.json").read_bytes()
        rows = read_csv(self.output / "scores.csv")
        for row in rows:
            if row["split"] == "test" or row["condition"] != "baseline":
                row["score"] = .5
        write_csv(self.output / "scores.csv", rows)
        analyze(self.output)
        self.assertEqual(original, (self.output / "thresholds.json").read_bytes())

    def test_incomplete_scores_rejected(self):
        run(self.manifest, self.config, self.output)
        rows = read_csv(self.output / "scores.csv")
        write_csv(self.output / "scores.csv", rows[:-1])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            analyze(self.output)

    def test_nonfinite_predictions_fail_visibly(self):
        class BadDetector:
            def predict(self, image):
                return float("nan")
        with patch("deepfake_lab.pipeline.load_detector", return_value=BadDetector()):
            with self.assertRaisesRegex(ValueError, "validation"):
                run(self.manifest, self.config, self.output)
        self.assertEqual(len(read_csv(self.output / "failures.csv")), 72 * 8)
        self.assertFalse((self.output / "report.html").exists())

    def test_synthetic_forbidden_in_research(self):
        with self.assertRaises(ValueError):
            validate_config(dict(self.spec, purpose="research"))

    def test_required_face_preprocessing_rejected_before_scoring(self):
        write_json(self.config, dict(self.spec, input_preprocessing="deepfakebench-aligned-256"))
        with self.assertRaisesRegex(ValueError, "face preprocessing"):
            run(self.manifest, self.config, self.output)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
