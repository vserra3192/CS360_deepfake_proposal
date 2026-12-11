"""Run the unchanged upstream alignment in independent worker processes."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from deepfake_lab.io import load_manifest, sha256, write_csv, write_json
from deepfake_lab.pretrained import ASSETS


def initialize(predictor_path):
    global detector, predictor
    import cv2
    import dlib
    cv2.setNumThreads(1)
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(predictor_path)


def prepare(task):
    import cv2
    from deepfake_lab.vendor.deepfakebench.alignment import extract_aligned_face_dlib
    index, row, output = task
    try:
        image = cv2.imread(row['path'])
        if image is None:
            raise ValueError('Unreadable original frame')
        crop, _, _ = extract_aligned_face_dlib(detector, predictor, image)
        if crop is None:
            raise ValueError('No alignable face found')
        filename = f'face_{index:06d}.png'
        if not cv2.imwrite(str(Path(output)/filename), crop):
            raise ValueError('Could not save face crop')
        return dict(row, path=filename, source_path=row['path'],
                    source_sha256=sha256(row['path']), preprocessing='deepfakebench-aligned-256'), None
    except Exception as exc:
        return None, dict(sample_id=row['sample_id'], video_id=row['video_id'], error=str(exc))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', default='data/fresh-frames/manifest.csv')
    parser.add_argument('--output', default='data/fresh-faces')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--predictor', default='weights/deepfakebench/shape_predictor_81_face_landmarks.dat')
    args = parser.parse_args()
    if args.workers < 1:
        raise ValueError('workers must be positive')
    if sha256(args.predictor) != ASSETS['landmarks']['sha256']:
        raise ValueError('Unexpected predictor hash')
    samples = load_manifest(args.manifest)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    results, failures = [], []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                             initargs=(str(Path(args.predictor).resolve()),)) as pool:
        for index, (row, failure) in enumerate(pool.map(prepare, ((i,r,str(output)) for i,r in enumerate(samples))),1):
            if failure: failures.append(failure)
            else: results.append(row)
            if index % 100 == 0: print(f'Aligned {index}/{len(samples)}; failed frames {len(failures)}',flush=True)
    bad = {r['video_id'] for r in failures}
    kept = [r for r in results if r['video_id'] not in bad]
    write_csv(output/'manifest.csv',kept,list(samples[0])+['source_path','source_sha256','preprocessing'])
    write_csv(output/'alignment_failures.csv',failures,['sample_id','video_id','error'])
    # Compare evenly spread completed crops with the serial upstream call.
    import cv2, dlib, numpy as np
    from deepfake_lab.vendor.deepfakebench.alignment import extract_aligned_face_dlib
    import inspect
    initialize(args.predictor)
    checked = []
    for index in sorted(set(np.linspace(0,len(results)-1,min(12,len(results)),dtype=int))):
        row=results[index]
        reference,_,_=extract_aligned_face_dlib(detector,predictor,cv2.imread(row['source_path']))
        if not np.array_equal(reference,cv2.imread(str(output/row['path']))):
            raise ValueError('Parallel alignment differs from serial upstream output')
        checked.append(row['sample_id'])
    write_json(output/'alignment.json',dict(
        source_manifest_sha256=sha256(args.manifest),predictor_sha256=sha256(args.predictor),
        input_frames=len(samples),kept_frames=len(kept),excluded_videos=sorted(bad),
        policy='Largest dlib face; upstream 5-point alignment to 256px; edits AFTER alignment',
        workers=args.workers,serial_parity_checks=checked,
        script_sha256=sha256(__file__),upstream_alignment_sha256=sha256(inspect.getfile(extract_aligned_face_dlib)),
        versions={'dlib':dlib.__version__,'opencv':cv2.__version__}))
    if bad:
        raise RuntimeError(f'{len(bad)} videos excluded by alignment; review failures before calibration')
    load_manifest(output/'manifest.csv')
    print(output/'manifest.csv',flush=True)


if __name__ == '__main__':
    main()
