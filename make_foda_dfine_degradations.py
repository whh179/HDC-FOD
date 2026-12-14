"""Create deterministic validation-only corruptions for the D-FINE pilot.

Ground-truth boxes and image dimensions are unchanged. These synthetic tests
locate weak conditions; they are not substitutes for real adverse-weather data.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter


def degrade(image, mode, boxes):
    if mode == "blur":
        return image.filter(ImageFilter.GaussianBlur(radius=2.0))
    if mode == "lowlight":
        return ImageEnhance.Brightness(image).enhance(0.30)
    if mode == "occlusion":
        image = image.copy()
        draw = ImageDraw.Draw(image)
        for x, y, w, h in boxes:
            # Cover the centre 35% of each annotated object's width/height.
            draw.rectangle((x + .325*w, y + .325*h, x + .675*w, y + .675*h),
                           fill=(60, 60, 60))
        return image
    if mode == "glare":
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        for x, y, w, h in boxes:
            draw.ellipse((x - .25*w, y - .25*h, x + 1.25*w, y + 1.25*h),
                         fill=(255, 255, 255, 150))
        return Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
    raise ValueError(mode)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/foda_dfine_pilot"))
    parser.add_argument("--train-only", action="store_true",
                        help="Create only the fixed mixed training images; reuse existing validation views.")
    args = parser.parse_args()
    if not args.train_only:
        annotations = json.loads((args.root / "annotations/instances_val.json").read_text(encoding="utf-8"))
        boxes_by_image = defaultdict(list)
        for annotation in annotations["annotations"]:
            boxes_by_image[annotation["image_id"]].append(annotation["bbox"])
        for mode in ("blur", "lowlight", "occlusion", "glare"):
            destination = args.root / "images" / f"val_{mode}"
            destination.mkdir(parents=True, exist_ok=True)
            for row in annotations["images"]:
                with Image.open(args.root / "images/val" / row["file_name"]) as original:
                    image = degrade(original.convert("RGB"), mode, boxes_by_image[row["id"]])
                    image.save(destination / row["file_name"], quality=95)
            print(f"{mode}: {len(annotations['images'])} images -> {destination}")

    # Same number of training images/optimizer updates as the clean-data pilot.
    # Both baseline and modified model must use this identical fixed mixture.
    train_annotations = json.loads(
        (args.root / "annotations/instances_train.json").read_text(encoding="utf-8"))
    train_boxes = defaultdict(list)
    for annotation in train_annotations["annotations"]:
        train_boxes[annotation["image_id"]].append(annotation["bbox"])
    mixed_dir = args.root / "images/train_mixed"
    mixed_dir.mkdir(parents=True, exist_ok=True)
    schedule = ("clean", "clean", "clean", "blur", "lowlight", "occlusion", "glare")
    manifest = {}
    for index, row in enumerate(sorted(train_annotations["images"], key=lambda item: item["id"])):
        mode = schedule[index % len(schedule)]
        source = args.root / "images/train" / row["file_name"]
        destination = mixed_dir / row["file_name"]
        if mode == "clean":
            shutil.copyfile(source, destination)
        else:
            with Image.open(source) as original:
                degrade(original.convert("RGB"), mode, train_boxes[row["id"]]).save(
                    destination, quality=95)
        manifest[row["file_name"]] = mode
    (args.root / "train_mixed_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"train_mixed: {len(train_annotations['images'])} images -> {mixed_dir}")


if __name__ == "__main__":
    main()
