"""Commit the complete-case cohort after visual review, before test inference."""
import argparse
import json
from collections import Counter
from pathlib import Path
from deepfake_lab.io import load_manifest, sha256, write_csv, write_json
from deepfake_lab.cohort import verify_cohort


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--exclude-source-group', action='append', default=[])
    args = parser.parse_args()
    root = Path('data/fresh-faces')
    planned = json.loads(Path('data/fresh-plan/cohort.portable.json').read_text())
    original_lock = json.loads(Path('configs/full-study.cohort-lock.json').read_text())
    config = json.loads(Path('configs/full-study.json').read_text())
    planned_hash = sha256('data/fresh-plan/cohort.portable.json')
    assert original_lock['cohort_sha256'] == planned_hash
    samples = load_manifest(root/'manifest.csv')
    alignment = json.loads((root/'alignment.json').read_text())
    failed = set(alignment['excluded_videos'])
    assert {r['video_id'] for r in planned} - {r['video_id'] for r in samples} == failed
    assert set(Counter(r['video_id'] for r in samples).values()) == {10}
    excluded_groups = set(args.exclude_source_group)
    assert excluded_groups <= {r['source_group'] for r in samples if r['split'] == 'test'}
    assert not excluded_groups & {r['source_group'] for r in samples if r['split'] == 'validation'}
    kept = [r for r in samples if r['source_group'] not in excluded_groups]
    ids = {r['video_id'] for r in kept}
    portable = [r for r in planned if r['video_id'] in ids]
    if (root/'manifest.ready.csv').exists():
        raise ValueError('Prepared freeze already exists; do not overwrite it')
    write_csv(root/'manifest.ready.csv', kept)
    write_json(root/'cohort.ready.json', portable)
    digest = sha256(root/'cohort.ready.json')
    verify_cohort(load_manifest(root/'manifest.ready.csv'), digest)
    exclusions = [dict(r, reason='alignment_failure' if r['video_id'] in failed else 'ambiguous_largest_face_source_group')
                  for r in planned if r['video_id'] not in ids]
    write_json(root/'exclusions.json', exclusions)
    review_path = Path('data/fresh-qc/visual-review.json')
    review = json.loads(review_path.read_text())
    review['ambiguity']['decision'] = ('Exclude entire source group before scoring' if excluded_groups else 'Retain group and disclose crop-label ambiguity')
    write_json(review_path, review)
    lock = dict(planned_cohort_sha256=planned_hash, prepared_cohort_sha256=digest,
                frames=len(kept), videos=len(portable), alignment_excluded_videos=len(failed),
                visual_review_excluded_videos=len(exclusions)-len(failed),
                exclusions_sha256=sha256(root/'exclusions.json'),
                manifest_sha256=sha256(root/'manifest.ready.csv'),
                alignment_sha256=sha256(root/'alignment.json'),
                visual_review_sha256=sha256(review_path),
                structural_qc_sha256=sha256('data/fresh-qc/structural-qc.json'),
                counts={split:dict(videos=sum(r['split']==split for r in portable),
                    methods=dict(Counter(r['method'] for r in portable if r['split']==split)),
                    source_groups=len({r['source_group'] for r in portable if r['split']==split}))
                    for split in ('validation','test')},
                evaluation_inference_performed=False,
                note='Original selection preserved; no replacements. Visual exclusions decided before detector evaluation.')
    write_json('configs/full-study.preparation-lock.json', lock)
    config['planned_cohort_commitment'] = planned_hash
    config['cohort_commitment'] = digest
    write_json('configs/full-study.json', config)
    print(json.dumps(lock, indent=2))


if __name__ == '__main__':
    main()
