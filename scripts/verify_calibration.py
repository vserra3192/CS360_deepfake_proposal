"""Verify saved calibration without performing any detector inference."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path
from deepfake_lab.calibration import verify_frozen
from deepfake_lab.cohort import verify_cohort
from deepfake_lab.io import load_manifest, read_csv, sha256, write_json
from deepfake_lab.metrics import aggregate_videos, choose_threshold, metrics


def independently_choose(rows):
    """Brute-force objective, separate from the optimized production sweep."""
    unique = sorted({r['score'] for r in rows})
    candidates = [0., math.nextafter(1., math.inf)]
    for a, b in zip(unique, unique[1:]):
        midpoint = a + (b-a)/2
        candidates.append(midpoint if midpoint > a else b)
    nr = sum(r['label']==0 for r in rows)
    nf = len(rows)-nr
    def objective(t):
        fn = sum(r['label']==1 and r['score'] < t for r in rows)
        fp = sum(r['label']==0 and r['score'] >= t for r in rows)
        return (fn*nr+fp*nf, abs(t-.5), -t)
    return min(candidates, key=objective)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', default='data/fresh-faces/manifest.ready.csv')
    parser.add_argument('--config', default='configs/full-study.json')
    parser.add_argument('--output', default='docs/calibration-audit.json')
    args = parser.parse_args()
    rows = load_manifest(args.manifest)
    config = json.loads(Path(args.config).read_text())
    artifact_path = Path(config['frozen_thresholds'])
    artifact = json.loads(artifact_path.read_text())
    verify_cohort(rows, config['cohort_commitment'])
    verify_frozen(artifact, rows, config)
    assert set(Counter(r['video_id'] for r in rows).values()) == {10}
    scores_path = artifact_path.parent/'baseline_scores.csv'
    assert sha256(scores_path) == artifact['baseline_scores_sha256']
    scores = read_csv(scores_path)
    assert {r['split'] for r in scores} == {'validation'}
    expected = {r['sample_id'] for r in rows if r['split']=='validation'}
    results = {}
    for name, levels in artifact['thresholds'].items():
        own = [dict(r, label=int(r['label']), score=float(r['score'])) for r in scores if r['detector']==name]
        assert Counter(r['sample_id'] for r in own) == Counter(expected)
        results[name] = {}
        for level, data in [('frame',own),('video',aggregate_videos(own))]:
            assert choose_threshold(data,artifact['policy']) == independently_choose(data) == levels[level]
            results[name][level] = dict(threshold=levels[level],calibration_fit_metrics=metrics(data,levels[level]))
    assert len(scores)==len(expected)*len(config['detectors'])
    for name, digest in artifact['software_sha256'].items():
        import deepfake_lab.calibration as module
        assert sha256(Path(module.__file__).with_name(name+'.py')) == digest
    write_json(args.output,dict(policy=artifact['policy'],calibration_frames=len(expected),
        calibration_videos=artifact['calibration_videos'],baseline_predictions=len(scores),
        calibration_fingerprint=artifact['calibration_fingerprint'],
        frozen_artifact_sha256=sha256(artifact_path),baseline_scores_sha256=sha256(scores_path),
        software_sha256=artifact['software_sha256'],thresholds=artifact['thresholds'],
        independent_brute_force_agreement=True,results=results,
        note='Fit-set metrics only, not held-out performance. No evaluation inference performed.'))
    print(json.dumps(artifact['thresholds'],indent=2))


if __name__ == '__main__':
    main()
