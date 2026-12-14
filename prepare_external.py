"""Convert the FOD-detect v1 Pascal VOC test export to the evaluation layout."""

import argparse
import json
from pathlib import Path
import re
from zipfile import ZipFile

from prepare_foda_full31 import parse_annotation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        members = archive.namelist()
        provenance = "\n".join(archive.read(name).decode("utf-8", errors="replace")
                               for name in members if name.endswith("README.roboflow.txt"))
        if not re.search(r"FOD-detect\s*-\s*v1\b", provenance, flags=re.IGNORECASE):
            parser.error("The paper uses the Pascal VOC export of FOD-detect v1.")
        annotations = {}
        images = {}
        for name in members:
            path = Path(name)
            if path.parent.name.lower() != "test":
                continue
            if path.suffix.lower() == ".xml":
                annotations[path.stem] = name
            elif path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                images[path.stem] = name
        if len(images) != 142 or not annotations.keys() <= images.keys():
            raise ValueError("Expected 142 test images with matching Pascal VOC annotation stems.")
        coco = dict(images=[], annotations=[], categories=[dict(id=0, name="FOD", supercategory="FOD")])
        pairs = []
        for ident, stem in enumerate(sorted(images), 1):
            member = images[stem]
            filename = Path(member).name
            width, height, boxes = parse_annotation(archive.read(annotations[stem])) if stem in annotations else (640, 640, [])
            if (width, height) != (640, 640):
                raise ValueError(f"Unexpected geometry: {filename}")
            coco["images"].append(dict(id=ident, file_name=filename, width=width, height=height))
            pairs.append((filename, member))
            for _, bbox in boxes:
                coco["annotations"].append(dict(id=len(coco["annotations"]) + 1, image_id=ident,
                                               category_id=0, bbox=bbox, area=bbox[2] * bbox[3], iscrowd=0))
        if len(coco["annotations"]) != 141:
            raise ValueError("Expected 141 annotated boxes in the test subset.")
        output = args.output
        output.mkdir(parents=True, exist_ok=False)
        image_dir = output / "images" / "test"
        image_dir.mkdir(parents=True)
        for name, member in pairs:
            (image_dir / name).write_bytes(archive.read(member))
        annotations_dir = output / "annotations"
        annotations_dir.mkdir()
        (annotations_dir / "instances_test.json").write_text(json.dumps(coco), encoding="utf-8")


if __name__ == "__main__":
    main()
