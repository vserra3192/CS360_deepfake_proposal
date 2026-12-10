"""Audit local fresh cohort assets; publish only aggregate integrity results.

Run from repository root with PYTHONPATH=src and FFmpeg/FFprobe on PATH.
No detector inference is performed.
"""
import json
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from deepfake_lab.cohort import verify_cohort
from deepfake_lab.io import load_manifest, sha256, write_json
from deepfake_lab.pretrained import ASSETS


def main():
    root = Path('data/fresh-plan')
    rows = load_manifest(root / 'videos.csv')
    lock = json.loads(Path('configs/full-study.cohort-lock.json').read_text())
    verify_cohort(rows, lock['cohort_sha256'])
    downloads = json.loads((root / 'downloads.json').read_text())
    expected = {r['video_id']: r for r in downloads['completed']}
    if len(expected) != len(rows) or downloads['manifest_sha256'] != sha256(root / 'videos.csv'):
        raise ValueError('Incomplete downloads or changed manifest')

    def check(row):
        digest = sha256(row['path'])
        if digest != expected[row['video_id']]['sha256']:
            raise ValueError('Changed downloaded media')
        probe = json.loads(subprocess.check_output([
            'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
            'stream=codec_name,width,height:format=duration', '-of', 'json', row['path']], text=True))
        if len(probe['streams']) != 1 or float(probe['format']['duration']) <= 0:
            raise ValueError('Missing valid video stream')
        subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-threads', '1',
                        '-i', row['path'], '-map', '0:v:0', '-an', '-f', 'null', '-'],
                       check=True, capture_output=True, timeout=180)
        return dict(video_id=row['video_id'], split=row['split'], sha256=digest,
                    bytes=Path(row['path']).stat().st_size, **probe['streams'][0])

    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(check, rows))
    hashes = {split: {r['sha256'] for r in records if r['split'] == split} for split in ['validation', 'test']}
    pilot_hashes = {r['sha256'] for r in json.loads(Path('data/pilot-plan/downloads.json').read_text())['completed']}
    if hashes['validation'] & hashes['test'] or (hashes['validation'] | hashes['test']) & pilot_hashes:
        raise ValueError('Exact duplicate media crosses an exclusion boundary')
    conversion = json.loads(Path('data/ffpp_metadata/conversion_dict.json').read_text())
    selection = json.loads((root / 'selection.json').read_text())
    def sources(pairs):
        return {conversion[x].split()[0] for pair in pairs for x in pair}
    excluded = set()
    for split in ['train', 'val']:
        excluded |= sources(json.loads(Path(f'data/ffpp_metadata/{split}.json').read_text()))
    excluded |= sources(json.loads(Path('data/pilot-plan/selection.json').read_text())['selected_pairs'])
    val = sources(selection['selected_pairs']['validation'])
    test = sources(selection['selected_pairs']['test'])
    if val & test or (val | test) & excluded:
        raise ValueError('Original source leakage')
    write_json(root / 'media-audit.json', records)
    weights = {}
    for name, asset in ASSETS.items():
        digest = sha256(Path('weights/deepfakebench') / asset['filename'])
        if digest != asset['sha256']:
            raise ValueError('Checkpoint hash mismatch')
        weights[name] = digest
    report = dict(
        cohort_sha256=lock['cohort_sha256'], videos=len(records),
        bytes=sum(r['bytes'] for r in records),
        counts={split: dict(Counter(r['method'] for r in rows if r['split'] == split)) for split in ['validation', 'test']},
        codecs=dict(Counter(r['codec_name'] for r in records)),
        full_video_decode_failures=0, cross_split_exact_duplicates=0,
        pilot_exact_duplicates=0, excluded_source_overlap=0, calibration_evaluation_source_overlap=0,
        asset_sha256=weights, checkpoint_independence='NOT CERTIFIED',
        evaluation_detector_inference='not run',
        verification='Official-source metadata, local download hashes, full FFmpeg video decoding; not publisher-signed media checksums',
    )
    write_json(Path('docs/cohort-audit.json'), report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
