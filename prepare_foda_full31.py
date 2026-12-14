"""Export complete FOD-A VOC 2.1 with all 31 labels and official splits.

The official test split is exported for later final evaluation only. A small
train/validation pilot is sampled solely from official trainval, with a gap
between sorted per-class source IDs to reduce adjacent-frame leakage.
"""

from __future__ import annotations

import argparse
import json
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET


def split_ids(archive: zipfile.ZipFile, prefix: str, name: str) -> list[str]:
    lines = archive.read(prefix + f"ImageSets/Main/{name}.txt").decode().splitlines()
    return [line.split()[0] for line in lines if line.strip()]


def parse_annotation(raw: bytes) -> tuple[int, int, list[tuple[str, list[float]]]]:
    root = ET.fromstring(raw)
    width = int(root.findtext("size/width"))
    height = int(root.findtext("size/height"))
    objects = []
    for item in root.findall("object"):
        box = item.find("bndbox")
        x0 = max(0.0, float(box.findtext("xmin")))
        y0 = max(0.0, float(box.findtext("ymin")))
        x1 = min(float(width), float(box.findtext("xmax")))
        y1 = min(float(height), float(box.findtext("ymax")))
        if x1 <= x0 or y1 <= y0:
            continue
        objects.append((item.findtext("name"), [x0, y0, x1 - x0, y1 - y0]))
    return width, height, objects


def summarize(dataset: dict) -> dict:
    areas = [row["area"] for row in dataset["annotations"]]
    by_id = {row["id"]: row["name"] for row in dataset["categories"]}
    counts = Counter(by_id[row["category_id"]] for row in dataset["annotations"])
    return {"images": len(dataset["images"]), "boxes": len(areas),
            "classes": len(counts),
            "area_lt256": sum(area < 256 for area in areas),
            "area_256_to_1023": sum(256 <= area < 1024 for area in areas),
            "area_ge1024": sum(area >= 1024 for area in areas),
            "per_class_boxes": dict(sorted(counts.items()))}


def subset(full: dict, image_ids: set[int]) -> dict:
    return {"images": [row for row in full["images"] if row["id"] in image_ids],
            "annotations": [row for row in full["annotations"]
                            if row["image_id"] in image_ids],
            "categories": full["categories"]}


def binary_view(full: dict) -> dict:
    """Retain the existing one-class FOD task without copying image files."""
    return {"images": full["images"],
            "annotations": [dict(row, category_id=0) for row in full["annotations"]],
            "categories": [{"id": 0, "name": "FOD", "supercategory": "FOD"}]}


def pilot_ids(full: dict, train_per_class: int, val_per_class: int,
              seed: int) -> tuple[set[int], set[int]]:
    first_label = {}
    for annotation in full["annotations"]:
        first_label.setdefault(annotation["image_id"], annotation["category_id"])
    by_class = defaultdict(list)
    for image in full["images"]:
        if image["id"] in first_label:
            by_class[first_label[image["id"]]].append(image["id"])
    train_ids, val_ids = set(), set()
    for category_id, ids in sorted(by_class.items()):
        ordered = sorted(ids)
        train_candidates = ordered[:int(len(ordered) * 0.60)]
        val_candidates = ordered[int(len(ordered) * 0.80):]
        generator = random.Random(seed + category_id)
        train_ids.update(generator.sample(train_candidates,
                                          min(train_per_class, len(train_candidates))))
        val_ids.update(generator.sample(val_candidates,
                                        min(val_per_class, len(val_candidates))))
    if train_ids & val_ids:
        raise AssertionError("pilot train/validation overlap")
    return train_ids, val_ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=Path("FOD-A.zip"))
    parser.add_argument("--output", type=Path, default=Path("data/foda_full31"))
    parser.add_argument("--pilot-train-per-class", type=int, default=100)
    parser.add_argument("--pilot-val-per-class", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.pilot_train_per_class < 1 or args.pilot_val_per_class < 1:
        parser.error("pilot sample counts must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty output: {args.output}")
    with zipfile.ZipFile(args.archive) as archive:
        prefix = next(name.split("/VOC2007/")[0] + "/VOC2007/"
                      for name in archive.namelist()
                      if "/VOC2007/Annotations/" in name)
        raw_splits = {name: split_ids(archive, prefix, name)
                      for name in ("trainval", "test")}
        official = {name: list(dict.fromkeys(ids)) for name, ids in raw_splits.items()}
        overlap = set(official["trainval"]) & set(official["test"])
        # The downloaded v2.1 lists repeat IDs and share four image IDs. Keep
        # those images in test only; retain an audit trail of every correction.
        official["trainval"] = [identifier for identifier in official["trainval"]
                                if identifier not in overlap]
        all_ids = {Path(name).stem for name in archive.namelist()
                   if name.startswith(prefix + "Annotations/") and name.endswith(".xml")}
        official["unassigned"] = sorted(all_ids - set(official["trainval"])
                                        - set(official["test"]))
        split_audit = {"raw_rows": {name: len(ids) for name, ids in raw_splits.items()},
                       "duplicate_rows_removed": {name: len(ids) - len(set(ids))
                                                  for name, ids in raw_splits.items()},
                       "shared_ids_kept_in_test_only": sorted(overlap),
                       "unassigned_images_excluded_from_pilot": len(official["unassigned"])}
        print("Source split audit: " + json.dumps(split_audit), flush=True)
        source = {}
        classes = set()
        for name, ids in official.items():
            records = []
            for identifier in ids:
                width, height, objects = parse_annotation(archive.read(
                    prefix + f"Annotations/{identifier}.xml"))
                classes.update(label for label, _ in objects)
                records.append((identifier, width, height, objects))
            source[name] = records
        category_ids = {label: index for index, label in enumerate(sorted(classes))}
        categories = [{"id": index, "name": label, "supercategory": "FOD"}
                      for label, index in category_ids.items()]
        args.output.mkdir(parents=True, exist_ok=True)
        annotation_dir = args.output / "annotations"
        annotation_dir.mkdir()
        exported = {}
        for name, records in source.items():
            image_dir = args.output / "images" / name
            image_dir.mkdir(parents=True)
            images, annotations = [], []
            for index, (identifier, width, height, objects) in enumerate(records, 1):
                image_id = int(identifier) + 1
                filename = f"{identifier}.jpg"
                (image_dir / filename).write_bytes(archive.read(
                    prefix + "JPEGImages/" + filename))
                images.append({"id": image_id, "file_name": filename,
                               "width": width, "height": height})
                for label, bbox in objects:
                    annotations.append({"id": len(annotations) + 1,
                                        "image_id": image_id,
                                        "category_id": category_ids[label],
                                        "bbox": bbox,
                                        "area": bbox[2] * bbox[3],
                                        "iscrowd": 0})
                if index % 5000 == 0:
                    print(f"{name}: {index}/{len(records)} images", flush=True)
            dataset = {"images": images, "annotations": annotations,
                       "categories": categories}
            (annotation_dir / f"instances_{name}.json").write_text(
                json.dumps(dataset, ensure_ascii=False), encoding="utf-8")
            exported[name] = dataset
        pilot_train, pilot_val = pilot_ids(exported["trainval"],
                                           args.pilot_train_per_class,
                                           args.pilot_val_per_class, args.seed)
        for name, ids in (("pilot_train", pilot_train), ("pilot_val", pilot_val)):
            dataset = subset(exported["trainval"], ids)
            (annotation_dir / f"instances_{name}.json").write_text(
                json.dumps(dataset, ensure_ascii=False), encoding="utf-8")
            exported[name] = dataset
        for name, dataset in exported.items():
            (annotation_dir / f"instances_{name}_binary.json").write_text(
                json.dumps(binary_view(dataset), ensure_ascii=False), encoding="utf-8")
        result = {"archive": str(args.archive), "pilot_uses_official_test": False,
                  "source_split_audit": split_audit,
                  "annotation_views": ["31 original categories", "binary FOD"],
                  "bbox_convention": "clamped source xyxy converted to xywh; matches existing pilot",
                  "category_names": sorted(classes),
                  "pilot_seed": args.seed,
                  "pilot_train_per_class": args.pilot_train_per_class,
                  "pilot_val_per_class": args.pilot_val_per_class,
                  "splits": {name: summarize(dataset) for name, dataset in exported.items()}}
        (args.output / "manifest.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({name: {key: value for key, value in summarize(dataset).items()
                                  if key != "per_class_boxes"}
                          for name, dataset in exported.items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
