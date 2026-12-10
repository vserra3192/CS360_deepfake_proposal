import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from deepfake_lab.cohort import allocate, source_components
from deepfake_lab.metrics import choose_threshold


class ThresholdPolicyTests(unittest.TestCase):
    def test_gap_midpoint_and_legacy_preservation(self):
        rows = [dict(label=0, score=.51), dict(label=1, score=.97)]
        self.assertEqual(choose_threshold(rows), .74)
        self.assertEqual(choose_threshold(rows, 'observed-v1'), .97)

    def test_against_exhaustive_balanced_accuracy(self):
        rng = np.random.default_rng(36)
        for _ in range(100):
            labels = [0] * 7 + [1] * 3
            scores = rng.integers(0, 11, 10) / 10
            rows = [dict(label=y, score=float(s)) for y, s in zip(labels, scores)]
            threshold = choose_threshold(rows)
            def error(t):
                return sum(r['label'] == 1 and r['score'] < t for r in rows) * 7 + sum(r['label'] == 0 and r['score'] >= t for r in rows) * 3
            candidates = [0, np.nextafter(1., np.inf), *scores]
            self.assertEqual(error(threshold), min(map(error, candidates)))
            self.assertEqual(threshold, choose_threshold(list(reversed(rows))))

    def test_ties_constant_scores_endpoints_and_adjacent_floats(self):
        for score in [0., .5, 1.]:
            rows = [dict(label=y, score=score) for y in [0, 1]]
            self.assertTrue(np.isfinite(choose_threshold(rows)))
        low, high = .5, np.nextafter(.5, 1.)
        self.assertEqual(choose_threshold([dict(label=0, score=low), dict(label=1, score=high)]), high)
        # Equally good interior operating points: prefer the larger one if equidistant.
        rows = [dict(label=y, score=s) for y, s in [(0, 0), (1, .25), (0, .75), (1, 1)]]
        self.assertEqual(choose_threshold(rows), .875)

    def test_invalid_calibration_rejected(self):
        for score in [float('nan'), float('inf'), -.1, 1.1]:
            with self.assertRaises(ValueError):
                choose_threshold([dict(label=0, score=score), dict(label=1, score=.9)])
        with self.assertRaises(ValueError):
            choose_threshold([dict(label=0, score=.2)])
        with self.assertRaises(ValueError):
            choose_threshold([dict(label=0, score=.2), dict(label=1, score=.8)], 'typo')


class SourceGroupingTests(unittest.TestCase):
    def test_transitive_original_source_overlap_reaches_train(self):
        splits = {'train': [('a', 'b')], 'val': [('c', 'd')], 'test': [('e', 'f'), ('g', 'h')]}
        conversion = {x: f'{x} 0' for x in 'abcdefgh'}
        conversion['e'] = 'a 1'
        conversion['g'] = 'f 1'
        groups = source_components(splits, conversion)
        self.assertEqual(groups['a'], groups['h'])
        self.assertNotEqual(groups['a'], groups['c'])
        with self.assertRaises(ValueError):
            source_components(splits, {k: v for k, v in conversion.items() if k != 'h'})

    def test_exact_allocation_keeps_components_intact_and_reproducible(self):
        components = {str(i): [(str(i), str(i))] * n for i, n in enumerate([2, 1, 1, 3, 1])}
        v, t = allocate(components, 2, 4, 361)
        self.assertFalse(set(v) & set(t))
        self.assertEqual(sum(len(components[g]) for g in v), 2)
        self.assertEqual(sum(len(components[g]) for g in t), 4)
        self.assertEqual((v, t), allocate(dict(reversed(list(components.items()))), 2, 4, 361))
        with self.assertRaises(ValueError):
            allocate(components, 5, 5, 361)

class FrozenCalibrationTests(unittest.TestCase):
    def test_changed_cohort_and_incomplete_frame_preparation_rejected(self):
        import hashlib
        from deepfake_lab.cohort import verify_cohort
        from deepfake_lab.demo import create_demo
        from deepfake_lab.io import write_json
        from deepfake_lab.pipeline import run
        row = dict(sample_id='v', video_id='v', source_group='g', label=0,
                   split='test', method='original', relative_path='original.mp4')
        digest = hashlib.sha256((json.dumps([row], indent=2) + '\n').encode()).hexdigest()
        verify_cohort([dict(row, sample_id='frame1'), dict(row, sample_id='frame2')], digest)
        with self.assertRaisesRegex(ValueError, 'commitment'):
            verify_cohort([dict(row, source_group='different')], digest)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = create_demo(root / 'data')
            config = root / 'config.json'
            write_json(config, dict(purpose='synthetic-smoke-test',
                                    detectors=[dict(name='demo', adapter='synthetic')],
                                    expected_frames_per_video=10))
            with self.assertRaisesRegex(ValueError, 'frame counts'):
                run(manifest, config, root / 'run')
            self.assertFalse((root / 'run').exists())

    def test_calibration_never_opens_test_media_and_run_uses_frozen_thresholds(self):
        from unittest.mock import patch
        from deepfake_lab.calibration import calibrate
        from deepfake_lab.demo import create_demo
        from deepfake_lab.io import load_manifest, read_csv, write_json
        from deepfake_lab.pipeline import run
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = create_demo(root / 'data')
            samples = load_manifest(manifest)
            config = dict(purpose='synthetic-smoke-test', threshold_policy='midpoint-v2',
                          detectors=[dict(name='demo', adapter='synthetic')],
                          conditions=['baseline', 'jpeg_25'], bootstrap_iterations=0)
            config_path = root / 'config.json'
            write_json(config_path, config)
            # Missing evaluation images must not prevent baseline calibration.
            test_sample = next(r for r in samples if r['split'] == 'test')
            path = Path(test_sample['path']); original = path.read_bytes(); path.unlink()
            artifact = calibrate(manifest, config_path, root / 'calibration')
            path.write_bytes(original)
            frozen = json.loads(artifact.read_text())
            self.assertEqual(frozen['calibration_frames'], sum(r['split'] == 'validation' for r in samples))
            config['frozen_thresholds'] = str(artifact)
            write_json(config_path, config)
            # Analysis must use the prior calibration rather than selecting again.
            with patch('deepfake_lab.pipeline.choose_threshold', side_effect=AssertionError('recalibrated')):
                run(manifest, config_path, root / 'run')
            self.assertEqual(json.loads((root / 'run/thresholds.json').read_text()), frozen['thresholds'])
            validation = next(r for r in samples if r['split'] == 'validation')
            Path(validation['path']).write_bytes(original)
            with self.assertRaisesRegex(ValueError, 'do not match'):
                run(manifest, config_path, root / 'invalid-run')
            self.assertFalse((root / 'invalid-run').exists())


if __name__ == '__main__':
    unittest.main()
