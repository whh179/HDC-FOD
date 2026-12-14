"""Prepare the fixed, shared corruption mixture for a bounded paired screen."""

import json
import shutil
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

from make_foda_dfine_degradations import degrade


def main():
    source = Path('data/foda_full31')
    target = Path('data/foda_expanded_pair')
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f'Refusing to overwrite: {target}')
    (target / 'annotations').mkdir(parents=True, exist_ok=True)
    report = {'source': str(source), 'test_used': False, 'splits': {}}
    for split, source_name in [('train', 'pilot_train'), ('val', 'pilot_val')]:
        annotation_path = source / 'annotations' / f'instances_{source_name}_binary.json'
        data = json.loads(annotation_path.read_text(encoding='utf-8'))
        shutil.copyfile(annotation_path, target / 'annotations' / f'instances_{split}.json')
        boxes = defaultdict(list)
        for row in data['annotations']:
            boxes[row['image_id']].append(row['bbox'])
        modes = (['train_mixed'] if split == 'train' else
                 ['val', 'val_blur', 'val_lowlight', 'val_occlusion', 'val_glare_a64'])
        for mode in modes:
            (target / 'images' / mode).mkdir(parents=True)
        schedule = ['clean', 'clean', 'clean', 'blur', 'lowlight', 'occlusion', 'glare']
        assigned = {}
        for index, row in enumerate(sorted(data['images'], key=lambda item: item['id'])):
            path = source / 'images/trainval' / row['file_name']
            with Image.open(path) as opened:
                image = opened.convert('RGB')
            if split == 'train':
                condition = schedule[index % len(schedule)]
                destination = target / 'images/train_mixed' / row['file_name']
                if condition == 'clean':
                    shutil.copyfile(path, destination)
                else:
                    degrade(image, condition, boxes[row['id']]).save(destination, quality=95)
                assigned[row['file_name']] = condition
            else:
                shutil.copyfile(path, target / 'images/val' / row['file_name'])
                for condition in ['blur', 'lowlight', 'occlusion']:
                    degrade(image, condition, boxes[row['id']]).save(
                        target / 'images' / f'val_{condition}' / row['file_name'], quality=95)
                overlay = Image.new('RGBA', image.size, (0, 0, 0, 0))
                draw = ImageDraw.Draw(overlay)
                for x, y, w, h in boxes[row['id']]:
                    draw.ellipse((x-.25*w, y-.25*h, x+1.25*w, y+1.25*h),
                                 fill=(255, 255, 255, 64))
                Image.alpha_composite(image.convert('RGBA'), overlay).convert('RGB').save(
                    target / 'images/val_glare_a64' / row['file_name'], quality=95)
            if (index + 1) % 1000 == 0:
                print(f'{split}: {index+1}/{len(data["images"])}', flush=True)
        report['splits'][split] = {'images': len(data['images']),
                                  'boxes': len(data['annotations'])}
        if split == 'train':
            (target / 'train_mixed_manifest.json').write_text(json.dumps(assigned), encoding='utf-8')
    report['corruptions'] = {'blur_radius': 2.0, 'brightness_factor': .30,
                             'occlusion_width_height_fraction': .35,
                             'training_glare_alpha': 150, 'validation_glare_alpha': 64}
    (target / 'manifest.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
