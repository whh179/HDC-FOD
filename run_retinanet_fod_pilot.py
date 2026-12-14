"""Bounded 31-class FOD-A baseline/paper reproduction pilot, with no new mechanism."""

import argparse
from collections import defaultdict
import contextlib
import hashlib
import io
import json
from pathlib import Path
import random
import time

from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import to_tensor
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from retinanet_fod_reproduction import build_model


class FODDataset(Dataset):
    def __init__(self, annotation, images, train=False, seed=42):
        self.data = json.loads(Path(annotation).read_text(encoding="utf-8"))
        self.rows = sorted(self.data["images"], key=lambda row: row["id"])
        self.annotations = defaultdict(list)
        for row in self.data["annotations"]:
            self.annotations[row["image_id"]].append(row)
        self.category_ids = sorted(row["id"] for row in self.data["categories"])
        self.to_index = {cid: i for i, cid in enumerate(self.category_ids)}
        self.images, self.train, self.seed = Path(images), train, seed
        self.epoch = 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.images / row["file_name"]) as file:
            image = to_tensor(file.convert("RGB"))
        annotations = self.annotations[row["id"]]
        boxes = torch.tensor([ann["bbox"] for ann in annotations], dtype=torch.float32).reshape(-1, 4)
        boxes[:, 2:] += boxes[:, :2]
        labels = torch.tensor([self.to_index[ann["category_id"]] for ann in annotations], dtype=torch.int64)
        if self.train and random.Random(self.seed + self.epoch * 1000003 + row["id"]).random() < .5:
            image = image.flip(-1)
            boxes[:, [0, 2]] = image.shape[-1] - boxes[:, [2, 0]]
        return image, {"boxes": boxes, "labels": labels}, row["id"]


def collate(batch):
    images, targets, identifiers = zip(*batch)
    return list(images), list(targets), list(identifiers)


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def cpu_state(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def evaluate(model, dataset, annotation_path, batch_size, device, prediction_path):
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate, num_workers=0)
    predictions = []
    model.eval()
    started = time.perf_counter()
    with torch.inference_mode():
        for images, _, identifiers in loader:
            outputs = model([image.to(device) for image in images])
            for identifier, output in zip(identifiers, outputs):
                boxes = output["boxes"].cpu()
                boxes[:, 2:] -= boxes[:, :2]
                for box, label, score in zip(boxes.tolist(), output["labels"].cpu().tolist(), output["scores"].cpu().tolist()):
                    predictions.append({"image_id": identifier, "category_id": dataset.category_ids[label],
                                        "bbox": box, "score": score})
    save_json(prediction_path, predictions)
    with contextlib.redirect_stdout(io.StringIO()):
        truth = COCO(str(annotation_path))
        if not predictions:
            detected = COCO()
            detected.dataset = {"images": truth.dataset["images"], "categories": truth.dataset["categories"], "annotations": []}
            detected.createIndex()
        else:
            detected = truth.loadRes(predictions)
        evaluator = COCOeval(truth, detected, "bbox")
        evaluator.params.imgIds = [row["id"] for row in dataset.rows]
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    return {"ap": float(evaluator.stats[0]), "ap50": float(evaluator.stats[1]),
            "ap75": float(evaluator.stats[2]), "ap_small": float(evaluator.stats[3]),
            "ar100": float(evaluator.stats[8]), "ar_small": float(evaluator.stats[9]), "images": len(dataset),
            "predictions": len(predictions), "seconds": time.perf_counter() - started}


def smoke(model, dataset, device):
    model.to(device).train()
    image, target, _ = dataset[0]
    target = {key: value.to(device) for key, value in target.items()}
    started = time.perf_counter()
    losses = model([image.to(device)], [target])
    loss = sum(losses.values())
    if not torch.isfinite(loss):
        raise RuntimeError("Nonfinite preflight loss")
    loss.backward()
    new_gradients = {}
    for group in ["biformer", "carafe"]:
        values = [p.grad for name, p in model.named_parameters() if group in name and p.grad is not None]
        if values:
            new_gradients[group] = {"tensors": len(values), "finite": all(bool(torch.isfinite(v).all()) for v in values),
                                    "l1": sum(float(v.abs().sum()) for v in values)}
    if isinstance(model.backbone.fpn, torch.nn.Module) and hasattr(model.backbone.fpn, "biformer"):
        if set(new_gradients) != {"biformer", "carafe"} or any(not v["finite"] or v["l1"] == 0 for v in new_gradients.values()):
            raise RuntimeError("Paper module does not receive finite, nonzero gradients")
    model.zero_grad(set_to_none=True)
    model.eval()
    with torch.inference_mode():
        output = model([image.to(device)])
        original_min, original_max = model.transform.min_size, model.transform.max_size
        model.transform.min_size, model.transform.max_size = (640,), 640
        try:
            larger = model([image.to(device)])
        finally:
            model.transform.min_size, model.transform.max_size = original_min, original_max
    torch.cuda.synchronize()
    return {"losses": {k: float(v.detach()) for k, v in losses.items()}, "gradients": new_gradients,
            "detections": len(output[0]["scores"]), "forward_640_detections": len(larger[0]["scores"]),
            "seconds": time.perf_counter() - started,
            "parameters": sum(p.numel() for p in model.parameters())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--input-size", type=int, default=320)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--variants", nargs="+", choices=["baseline", "paper"], default=["baseline", "paper"])
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for this bounded pilot")
    device = torch.device("cuda")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    train_ann = Path("data/foda_full31/annotations/instances_pilot_train.json")
    val_ann = Path("data/foda_full31/annotations/instances_pilot_val.json")
    train = FODDataset(train_ann, "data/foda_full31/images/trainval", train=True, seed=args.seed)
    val = FODDataset(val_ann, "data/foda_full31/images/trainval")
    train_ids = {row["id"] for row in train.rows}
    val_ids = {row["id"] for row in val.rows}
    official_test = json.loads(Path("data/foda_full31/annotations/instances_test.json").read_text(encoding="utf-8"))
    test_ids = {row["id"] for row in official_test["images"]}
    assert train_ids.isdisjoint(val_ids | test_ids) and val_ids.isdisjoint(test_ids)
    assert train.category_ids == val.category_ids and len(val.category_ids) == 31
    weights_dir = Path("runs/torch_cache/hub/checkpoints")
    weights_dir.mkdir(parents=True, exist_ok=True)
    print("Preparing official torchvision RetinaNet COCO-V1 weights (cached after download).", flush=True)
    coco_state = torch.hub.load_state_dict_from_url(
        "https://download.pytorch.org/models/retinanet_resnet50_fpn_coco-eeacb38b.pth",
        model_dir=str(weights_dir), progress=True, check_hash=True, map_location="cpu", weights_only=True,
    )
    torch.manual_seed(args.seed)
    initial_model = build_model("baseline", 31, args.input_size, coco_state=coco_state)
    shared_state = cpu_state(initial_model)
    del initial_model, coco_state
    torch.save(shared_state, args.output / "shared_initialization.pth")
    result = {
        "reference_doi": "10.1007/s11227-026-08833-7", "experiment": "approximate architecture reproduction pilot",
        "classes": 31, "train_images": len(train), "validation_images": len(val), "test_used": False,
        "config": vars(args) | {"output": str(args.output)},
        "optimizer": {"name": "SGD", "lr": .001, "momentum": .9, "weight_decay": .0005},
        "deviations": ["pilot subset and short schedule instead of full data and 200 epochs",
                       "320 input by default instead of the reported 640 FOD-Tiny comparison",
                       "FrozenBatchNorm for the small batch", "torchvision 0.22.1 / PyTorch 2.7.1",
                       "one residual BRA/FFN block on projected C5; n_win=7, heads=8, topk=4, FFN ratio=4",
                       "CARAFE parameters shared across two FPN upsampling sites as in active author code",
                       "automatic padding/cropping for nondivisible shapes; raw code could not run",
                       "horizontal flip training augmentation; score threshold .005; COCO maxDets=100"],
        "variants": {},
    }
    save_json(args.output / "result.json", result)
    for variant in args.variants:
        torch.manual_seed(args.seed)
        model = build_model(variant, 31, args.input_size, shared_state=shared_state)
        state = model.state_dict()
        if not all(torch.equal(value, state[name]) for name, value in shared_state.items()):
            raise RuntimeError("Common model initialization differs")
        entry = {"shared_initialization_equal": True, "shared_tensors": len(shared_state),
                 "preflight": smoke(model, train, device), "epochs": [], "evaluations": {}}
        result["variants"][variant] = entry
        print(f"{variant} preflight: {json.dumps(entry['preflight'])}", flush=True)
        save_json(args.output / "result.json", result)
        if args.preflight_only:
            del model
            torch.cuda.empty_cache()
            continue
        optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=.001, momentum=.9, weight_decay=.0005)
        scaler = torch.amp.GradScaler("cuda", init_scale=512)
        applied_steps = [0]
        hook = optimizer.register_step_post_hook(lambda *_: applied_steps.__setitem__(0, applied_steps[0] + 1))
        variant_dir = args.output / variant
        variant_dir.mkdir()
        for epoch in range(args.epochs):
            train.epoch = epoch
            generator = torch.Generator().manual_seed(args.seed + epoch)
            loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, generator=generator,
                                num_workers=0, collate_fn=collate)
            model.train()
            epoch_start = time.perf_counter()
            order = hashlib.sha256()
            sums = defaultdict(float)
            step_before = applied_steps[0]
            with (variant_dir / "training.jsonl").open("a", encoding="utf-8") as log:
                for step, (images, targets, identifiers) in enumerate(loader, 1):
                    order.update((",".join(map(str, identifiers)) + ";").encode())
                    images = [image.to(device) for image in images]
                    targets = [{key: value.to(device) for key, value in target.items()} for target in targets]
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        losses = model(images, targets)
                        loss = sum(losses.values())
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"Nonfinite loss at {variant} epoch {epoch + 1} step {step}")
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
                    scaler.step(optimizer)
                    scaler.update()
                    record = {"epoch": epoch + 1, "step": step, "loss": float(loss.detach()),
                              "classification": float(losses["classification"].detach()),
                              "bbox_regression": float(losses["bbox_regression"].detach()),
                              "grad_norm": float(grad_norm), "scale": scaler.get_scale()}
                    log.write(json.dumps(record) + "\n")
                    for key in ["loss", "classification", "bbox_regression"]:
                        sums[key] += record[key]
                    if step == 1 or step % 100 == 0 or step == len(loader):
                        elapsed = time.perf_counter() - epoch_start
                        print(f"{variant} epoch {epoch+1}/{args.epochs} [{step}/{len(loader)}] "
                              f"loss={record['loss']:.4f} elapsed={elapsed:.0f}s ETA={(len(loader)-step)*elapsed/step:.0f}s", flush=True)
                        log.flush()
            epoch_report = {"epoch": epoch + 1, "batches": len(loader), "optimizer_updates": applied_steps[0] - step_before,
                            "sample_order_sha256": order.hexdigest(), "seconds": time.perf_counter() - epoch_start,
                            "losses": {key: value / len(loader) for key, value in sums.items()}}
            entry["epochs"].append(epoch_report)
            torch.save({"model": cpu_state(model), "variant": variant, "epoch": epoch+1,
                        "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                        "input_size": args.input_size, "category_ids": train.category_ids}, variant_dir / "last.pth")
            entry["evaluations"][f"clean_epoch_{epoch+1}"] = evaluate(
                model, val, val_ann, args.batch_size, device, variant_dir / f"predictions_clean_epoch_{epoch+1}.json")
            print(f"{variant} validation epoch {epoch+1}: {entry['evaluations'][f'clean_epoch_{epoch+1}']}", flush=True)
            save_json(args.output / "result.json", result)
        hook.remove()
        for condition in ["blur", "lowlight", "occlusion", "glare_a64"]:
            dataset = FODDataset(val_ann, f"data/foda_expanded_pair/images/val_{condition}")
            entry["evaluations"][condition] = evaluate(model, dataset, val_ann, args.batch_size, device,
                                                        variant_dir / f"predictions_{condition}.json")
            print(f"{variant} {condition}: {entry['evaluations'][condition]}", flush=True)
            save_json(args.output / "result.json", result)
        del model, optimizer, scaler
        torch.cuda.empty_cache()
    if len(args.variants) == 2 and not args.preflight_only:
        baseline, paper = (result["variants"][name] for name in ["baseline", "paper"])
        result["sample_orders_equal"] = [row["sample_order_sha256"] for row in baseline["epochs"]] == [row["sample_order_sha256"] for row in paper["epochs"]]
        result["comparison_pp"] = {
            condition: {metric: 100 * (paper["evaluations"][condition][metric] - baseline["evaluations"][condition][metric])
                        for metric in ["ap", "ap50", "ap_small"]}
            for condition in baseline["evaluations"]
        }
    result["complete"] = True
    save_json(args.output / "result.json", result)
    print(f"Saved {args.output / 'result.json'}", flush=True)


if __name__ == "__main__":
    main()
