"""Freeze calibration-only thresholds before evaluation inference."""
import hashlib
import json
import math
from pathlib import Path

from PIL import Image

from .detectors import load_detector
from .io import load_manifest, sha256, write_csv, write_json
from .metrics import aggregate_videos, choose_threshold


def calibration_fingerprint(samples, config):
    settings = {k: config.get(k) for k in ('detectors', 'input_preprocessing', 'threshold_policy')}
    records = [{**{k: r[k] for k in ('sample_id', 'video_id', 'source_group', 'label', 'method')},
                'sha256': sha256(r['path'])} for r in samples if r['split'] == 'validation']
    payload = dict(settings=settings, samples=sorted(records, key=lambda r: r['sample_id']))
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def calibrate(manifest, config_path, output):
    from .pipeline import validate_config
    config = json.loads(Path(config_path).read_text())
    config.setdefault('threshold_policy', 'midpoint-v2')
    validate_config(config)
    samples = load_manifest(manifest)
    if config.get("cohort_commitment"):
        from .cohort import verify_cohort
        verify_cohort(samples, config["cohort_commitment"])
    if config.get("expected_frames_per_video"):
        from collections import Counter
        counts = Counter(r["video_id"] for r in samples)
        if set(counts.values()) != {config["expected_frames_per_video"]}:
            raise ValueError("Prepared cohort has unexpected frame counts")
    validation = [r for r in samples if r['split'] == 'validation']
    if config.get('input_preprocessing') and any(r.get('preprocessing') != config['input_preprocessing'] for r in validation):
        raise ValueError('Missing required face preprocessing')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    fingerprint = calibration_fingerprint(validation, config)
    scores, thresholds = [], {}
    for spec in config['detectors']:
        detector = load_detector(spec)
        own = []
        for row in validation:
            with Image.open(row['path']) as image:
                score = float(detector.predict(image.convert('RGB')))
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError('Invalid calibration score; no thresholds frozen')
            own.append(dict(row, score=score, detector=spec['name']))
        thresholds[spec['name']] = {
            'frame': choose_threshold(own, config['threshold_policy']),
            'video': choose_threshold(aggregate_videos(own), config['threshold_policy']),
        }
        scores.extend(own)
    write_csv(output / 'baseline_scores.csv', scores)
    write_json(output / 'config.json', config)
    # Only written when every calibration frame succeeds; failure is never hidden.
    write_json(output / 'thresholds.frozen.json', {
        'policy': config['threshold_policy'], 'calibration_fingerprint': fingerprint,
        'software_sha256': {name: sha256(Path(__file__).with_name(name + '.py'))
                            for name in ('calibration', 'metrics', 'detectors', 'pretrained')},
        'baseline_scores_sha256': sha256(output / 'baseline_scores.csv'),
        'calibration_frames': len(validation),
        'calibration_videos': len({r['video_id'] for r in validation}),
        'thresholds': thresholds,
    })
    return output / 'thresholds.frozen.json'


def verify_frozen(artifact, samples, config):
    if artifact['policy'] != config['threshold_policy'] or artifact['calibration_fingerprint'] != calibration_fingerprint(samples, config):
        raise ValueError('Frozen thresholds do not match calibration inputs/model/settings')
    if set(artifact['thresholds']) != {d['name'] for d in config['detectors']}:
        raise ValueError('Frozen detector names mismatch')
    for levels in artifact['thresholds'].values():
        if set(levels) != {'frame', 'video'} or any(not math.isfinite(t) or not 0 <= t <= math.nextafter(1., math.inf) for t in levels.values()):
            raise ValueError('Invalid frozen thresholds')
