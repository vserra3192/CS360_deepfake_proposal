"""Create private contact sheets and structural QC for the frozen face crops."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from deepfake_lab.io import load_manifest, sha256, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', default='data/fresh-faces/manifest.csv')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    rows = load_manifest(args.manifest)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    videos = defaultdict(list)
    warnings, hashes, cross_split = [], {}, []
    for row in rows:
        path = Path(row['path'])
        digest = sha256(path)
        if digest in hashes and hashes[digest] != row['split']:
            cross_split.append(row['sample_id'])
        hashes[digest] = row['split']
        if sha256(row['source_path']) != row['source_sha256']:
            raise ValueError('Source-frame hash mismatch')
        with Image.open(path) as image:
            if image.size != (256, 256) or image.mode != 'RGB':
                raise ValueError('Invalid crop shape or mode')
            arr = np.asarray(image)
            black = float(np.mean(np.all(arr == 0, axis=2)))
            std = float(arr.std())
            if black > .05 or std < 10:
                warnings.append(dict(sample_id=row['sample_id'], video_id=row['video_id'],
                                     black_fraction=black, pixel_std=std))
        videos[row['video_id']].append(row)
    if cross_split:
        raise ValueError('Exact crop duplicate crosses calibration/evaluation')
    items = list(videos.items())
    # Every crop appears in a sheet: one video per row, ten timestamp-ordered crops.
    for start in range(0, len(items), 8):
        selected = items[start:start+8]
        sheet = Image.new('RGB', (1440, 160 * len(selected)), 'white')
        draw = ImageDraw.Draw(sheet)
        for j, (video, samples) in enumerate(selected):
            if len(samples) != 10:
                raise ValueError('Unexpected frames per video')
            y = j * 160
            draw.text((4,y+4), f"V{start+j:03d}\n{samples[0]['split']}\n{samples[0]['method']}\nlabel {samples[0]['label']}", fill='black')
            for k, row in enumerate(samples):
                with Image.open(row['path']) as face:
                    sheet.paste(face.resize((128,128)), (160+128*k, y+20))
                draw.text((160+128*k,y+2),f"f{k}: {float(row['timestamp_seconds']):.2f}s",fill='black')
        sheet.save(output/f'crops_{start//8:02d}.jpg', quality=94)
    # Source/crop comparisons at the midpoint for every video, to inspect context.
    for start in range(0, len(items), 20):
        sheet = Image.new('RGB',(1200, ((min(20,len(items)-start)+3)//4)*230),'white')
        draw = ImageDraw.Draw(sheet)
        for j,(video,samples) in enumerate(items[start:start+20]):
            row=samples[5];x=(j%4)*300;y=(j//4)*230
            draw.text((x+3,y+3),f"V{start+j:03d} {row['split']} {row['method']}",fill='black')
            with Image.open(row['source_path']) as source:
                source.thumbnail((290,150));sheet.paste(source,(x,y+20))
            with Image.open(row['path']) as face:
                sheet.paste(face.resize((90,90)),(x+205,y+135))
        sheet.save(output/f'context_{start//20:02d}.jpg',quality=94)
    write_json(output/'structural-qc.json',dict(
        frames=len(rows),videos=len(videos),dimensions=[256,256],mode='RGB',
        split_frames=dict(Counter(r['split'] for r in rows)),
        class_videos={split:dict(Counter(str(v[0]['label']) for v in videos.values() if v[0]['split']==split)) for split in ['validation','test']},
        unique_crop_hashes=len(hashes),cross_split_exact_duplicates=0,
        source_hashes_verified=len(rows),warnings=warnings,
        manifest_sha256=sha256(args.manifest),
        note='Warnings flag black padding/low variation for review, not automatic exclusion; visual review is recorded separately.'))
    print(f'{len(rows)} crops; {len(videos)} videos; {len(warnings)} padding/variation warnings.')


if __name__ == '__main__':
    main()
