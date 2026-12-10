import hashlib
import importlib.util
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from deepfake_lab import ffpp
from deepfake_lab.io import load_manifest, read_csv, write_csv
from deepfake_lab.extract import extract


class SplitPlanningTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.splits = self.root / "splits"
        self.splits.mkdir()
        values = {"train": [["800", "801"]], "val": [["900", "901"]],
                  "test": [[str(100 + i), str(101 + i)] for i in range(0, 16, 2)]}
        self.hashes = {}
        for split, pairs in values.items():
            path = self.splits / f"{split}.json"
            path.write_text(json.dumps(pairs))
            self.hashes[split] = hashlib.sha256(path.read_bytes()).hexdigest()

    def plan(self, output):
        with patch.dict(ffpp.SPLIT_HASHES, self.hashes, clear=True):
            return ffpp.plan(self.root / "media", self.splits, self.root / output)

    def test_balanced_disjoint_repeatable_plan(self):
        rows = load_manifest(self.plan("one"))
        repeated = load_manifest(self.plan("two"))
        self.assertEqual(rows, repeated)
        self.assertEqual(len(rows), 24)
        val = {r["source_group"] for r in rows if r["split"] == "validation"}
        test = {r["source_group"] for r in rows if r["split"] == "test"}
        self.assertFalse(val & test)
        for group in val | test:
            samples = [r for r in rows if r["source_group"] == group]
            self.assertEqual(sum(r["label"] for r in samples), 2)
            self.assertEqual({r["method"] for r in samples}, {"original", "Deepfakes", "Face2Face"})

    def test_training_overlap_rejected(self):
        path = self.splits / "train.json"
        path.write_text('[["100", "800"]]')
        self.hashes["train"] = hashlib.sha256(path.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            self.plan("leak")

    def test_unexpected_metadata_rejected(self):
        (self.splits / "test.json").write_text("[]")
        with self.assertRaisesRegex(ValueError, "hash"):
            self.plan("altered")


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg integration dependency missing")
class ExtractionIntegrationTests(unittest.TestCase):
    def test_real_codec_extraction_preserves_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            template = root / "template.mp4"
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                            "testsrc=size=64x64:rate=10", "-t", "1", "-pix_fmt", "yuv420p",
                            str(template)], check=True)
            rows = []
            for split in ("validation", "test"):
                for label in (0, 1):
                    sid = f"{split}_{label}"
                    path = root / f"{sid}.mp4"
                    shutil.copyfile(template, path)
                    rows.append(dict(sample_id=sid, video_id=sid, source_group=split,
                                     path=str(path), label=label, split=split, method="fixture",
                                     relative_path=path.name))
            manifest = root / "videos.csv"
            write_csv(manifest, rows)
            result = extract(manifest, root / "frames", frames=3)
            frames = load_manifest(result)
            self.assertEqual(len(frames), 12)
            self.assertTrue(all(Path(r["path"]).is_file() for r in frames))
            self.assertTrue(all(r["relative_path"].endswith(".mp4") for r in frames))


HAS_RESEARCH = all(importlib.util.find_spec(name) is not None for name in
                   ("torch", "cv2", "efficientnet_pytorch", "dlib", "skimage"))
HAS_WEIGHTS = all((Path("weights/deepfakebench") / name).is_file() for name in
                  ("xception_best.pth", "effnb4_best.pth", "shape_predictor_81_face_landmarks.dat"))


@unittest.skipUnless(HAS_RESEARCH and HAS_WEIGHTS, "Optional research dependencies/checkpoints missing")
class PretrainedTests(unittest.TestCase):
    def test_official_checkpoints_repeatable_and_hash_checked(self):
        from PIL import Image
        from deepfake_lab.pretrained import ASSETS, DeepfakeBenchDetector
        image = Image.new("RGB", (128, 96), (80, 120, 150))
        for name in ("xception", "efficientnetb4"):
            path = Path("weights/deepfakebench") / ASSETS[name]["filename"]
            detector = DeepfakeBenchDetector(name, path)
            a, b = detector.predict(image), detector.predict(image)
            self.assertGreaterEqual(a, 0)
            self.assertLessEqual(a, 1)
            self.assertEqual(a, b)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                DeepfakeBenchDetector(name, path, expected_sha256="0" * 64)

    def test_alignment_on_reference_photo(self):
        import cv2
        import dlib
        from skimage import data
        from deepfake_lab.vendor.deepfakebench.alignment import extract_aligned_face_dlib
        image = cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)
        detector = dlib.get_frontal_face_detector()
        predictor = dlib.shape_predictor("weights/deepfakebench/shape_predictor_81_face_landmarks.dat")
        face, landmarks, _ = extract_aligned_face_dlib(detector, predictor, image)
        self.assertEqual(face.shape, (256, 256, 3))
        self.assertEqual(landmarks.shape, (81, 2))


if __name__ == "__main__":
    unittest.main()
