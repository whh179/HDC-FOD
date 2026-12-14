"""Matched short improvement screen after the paper-architecture reproduction.

Both arms use the SAME deterministic photometric/occlusion augmentation. The
candidate additionally aligns small annotated FOD region features to a frozen
clean-image teacher initialized from the same reproduced checkpoint. This is a
candidate training mechanism, not a verified originality/publication claim.
"""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision.ops import roi_align
from torchvision.transforms.functional import gaussian_blur

from retinanet_fod_reproduction import build_model
from run_retinanet_fod_pilot import FODDataset, collate, cpu_state, evaluate, save_json


def corrupt(image, target, identifier):
    mode = ["clean", "clean", "clean", "blur", "lowlight", "occlusion", "glare"][identifier % 7]
    if mode == "clean":
        return image, mode
    if mode == "blur":
        return gaussian_blur(image, [9, 9], [2., 2.]), mode
    if mode == "lowlight":
        return image * .3, mode
    output = image.clone()
    height, width = image.shape[-2:]
    for box in target["boxes"]:
        x1, y1, x2, y2 = box.tolist()
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        bw, bh = x2 - x1, y2 - y1
        if mode == "occlusion":
            xa, xb = max(0, int(cx - .175 * bw)), min(width, int(cx + .175 * bw) + 1)
            ya, yb = max(0, int(cy - .175 * bh)), min(height, int(cy + .175 * bh) + 1)
            output[:, ya:yb, xa:xb] = .5
        else:
            yy = torch.arange(height, device=image.device)[:, None]
            xx = torch.arange(width, device=image.device)[None, :]
            mask = ((xx - cx) / max(.75 * bw, 1)) ** 2 + ((yy - cy) / max(.75 * bh, 1)) ** 2 <= 1
            output[:, mask] = output[:, mask] * .5 + .5
    return output, mode


def small_region_loss(student_features, teacher_features, targets, images, modes, input_size):
    rois = []
    for batch_index, (target, image, mode) in enumerate(zip(targets, images, modes)):
        if mode == "clean":
            continue
        boxes = target["boxes"]
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        boxes = boxes[areas < 1024].clone()
        if not len(boxes):
            continue
        # All pilot images are square. Map SOURCE boxes to the detector's resized image.
        boxes[:, [0, 2]] *= input_size / image.shape[-1]
        boxes[:, [1, 3]] *= input_size / image.shape[-2]
        rois.append(torch.cat([boxes.new_full((len(boxes), 1), batch_index), boxes], dim=1))
    if not rois:
        return next(iter(student_features.values())).sum() * 0, 0
    rois = torch.cat(rois).float()
    losses = []
    for level in ["0", "1"]:  # P3/P4, where small FOD spatial evidence is represented.
        student = student_features[level].float()
        teacher = teacher_features[level].float().detach()
        scale = student.shape[-1] / input_size
        a = roi_align(student, rois, output_size=3, spatial_scale=scale, sampling_ratio=2, aligned=True).mean((2, 3))
        b = roi_align(teacher, rois, output_size=3, spatial_scale=scale, sampling_ratio=2, aligned=True).mean((2, 3))
        losses.append((1 - F.cosine_similarity(a, b, dim=1, eps=1e-6)).mean())
    return torch.stack(losses).mean(), len(rois)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--consistency-weight", type=float, default=.1)
    args = parser.parse_args()
    parent_result = json.loads((args.parent_run / "result.json").read_text(encoding="utf-8"))
    if not parent_result.get("complete"):
        raise RuntimeError("Finish both reproduction arms before starting an improvement screen")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device("cuda")
    input_size = parent_result["config"]["input_size"]
    checkpoint_path = args.parent_run / "paper/last.pth"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    num_classes = len(checkpoint["category_ids"])
    initial_state = checkpoint["model"]
    val_ann = Path("data/foda_full31/annotations/instances_pilot_val.json")
    train = FODDataset("data/foda_full31/annotations/instances_pilot_train.json",
                       "data/foda_full31/images/trainval", train=True)
    teacher = build_model("paper", num_classes, input_size)
    teacher.load_state_dict(initial_state, strict=True)
    teacher.to(device).eval().requires_grad_(False)
    result = {
        "experiment": "candidate small-FOD clean/degraded region feature consistency",
        "parent_checkpoint": str(checkpoint_path), "class_count": num_classes,
        "initialization": "both students and frozen teacher equal reproduced paper checkpoint",
        "steps_requested": args.steps, "batch_size": args.batch_size,
        "consistency_weight": args.consistency_weight, "source_small_area_cutoff": 1024,
        "optimizer": {"name": "SGD", "lr": .0005, "momentum": .9, "weight_decay": .0005},
        "teacher": "frozen clean-image backbone; no teacher or added inference module at test time",
        "control": "same augmented images; detection loss only",
        "validation": "same 619 pilot validation IDs; no official test",
        "variants": {},
    }
    save_json(args.output / "result.json", result)
    for variant in ["augmentation_control", "region_consistency"]:
        torch.manual_seed(42)
        model = build_model("paper", num_classes, input_size)
        model.load_state_dict(initial_state, strict=True)
        assert all(torch.equal(v, model.state_dict()[k]) for k, v in initial_state.items())
        model.to(device).train()
        features = {}

        def capture(_module, _inputs, output):
            features.clear()
            features.update(output)

        feature_hook = model.backbone.register_forward_hook(capture)
        optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=.0005,
                                    momentum=.9, weight_decay=.0005)
        scaler = torch.amp.GradScaler("cuda", init_scale=512)
        updates = [0]
        update_hook = optimizer.register_step_post_hook(lambda *_: updates.__setitem__(0, updates[0] + 1))
        loader = DataLoader(train, batch_size=args.batch_size, shuffle=True,
                            generator=torch.Generator().manual_seed(1042), num_workers=0, collate_fn=collate)
        if args.steps > len(loader):
            raise ValueError("This bounded screen permits at most one pass through pilot training IDs")
        output_dir = args.output / variant
        output_dir.mkdir()
        mode_counts = defaultdict(int)
        order = hashlib.sha256()
        started = time.perf_counter()
        total_rois, nonzero_consistency_steps = 0, 0
        with (output_dir / "training.jsonl").open("w", encoding="utf-8") as log:
            for step, (images, targets, identifiers) in enumerate(loader, 1):
                if step > args.steps:
                    break
                order.update((",".join(map(str, identifiers)) + ";").encode())
                images = [image.to(device) for image in images]
                targets = [{k: v.to(device) for k, v in target.items()} for target in targets]
                augmented, modes = [], []
                for image, target, identifier in zip(images, targets, identifiers):
                    changed, mode = corrupt(image, target, identifier)
                    augmented.append(changed)
                    modes.append(mode)
                    mode_counts[mode] += 1
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    detection_losses = model(augmented, targets)
                    detection_loss = sum(detection_losses.values())
                    consistency = detection_loss.new_zeros(())
                    n_rois = 0
                    if variant == "region_consistency":
                        with torch.no_grad():
                            teacher_images, _ = teacher.transform(images, None)
                            teacher_features = teacher.backbone(teacher_images.tensors)
                        consistency, n_rois = small_region_loss(features, teacher_features, targets,
                                                                images, modes, input_size)
                    loss = detection_loss + args.consistency_weight * consistency
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite loss at {variant} step {step}")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
                scaler.step(optimizer)
                scaler.update()
                record = {"step": step, "detection_loss": float(detection_loss.detach()),
                          "consistency_loss": float(consistency.detach()), "small_rois": n_rois,
                          "scale": scaler.get_scale()}
                total_rois += n_rois
                nonzero_consistency_steps += int(n_rois > 0)
                log.write(json.dumps(record) + "\n")
                features.clear()
                if step == 1 or step % 100 == 0 or step == args.steps:
                    print(f"{variant} [{step}/{args.steps}] det={record['detection_loss']:.4f} "
                          f"region={record['consistency_loss']:.4f} elapsed={time.perf_counter()-started:.0f}s", flush=True)
                    log.flush()
        feature_hook.remove()
        update_hook.remove()
        entry = {"steps": args.steps, "optimizer_updates": updates[0], "sample_order_sha256": order.hexdigest(),
                 "augmentation_counts": dict(mode_counts), "small_roi_instances": total_rois,
                 "steps_with_small_roi_loss": nonzero_consistency_steps,
                 "training_seconds": time.perf_counter() - started, "evaluations": {}}
        result["variants"][variant] = entry
        torch.save({"model": cpu_state(model), "variant": variant, "input_size": input_size,
                    "category_ids": checkpoint["category_ids"]}, output_dir / "last.pth")
        for condition in ["clean", "blur", "lowlight", "occlusion", "glare_a64"]:
            directory = "data/foda_full31/images/trainval" if condition == "clean" else f"data/foda_expanded_pair/images/val_{condition}"
            dataset = FODDataset(val_ann, directory)
            entry["evaluations"][condition] = evaluate(model, dataset, val_ann, args.batch_size, device,
                                                        output_dir / f"predictions_{condition}.json")
            print(f"{variant} {condition}: {entry['evaluations'][condition]}", flush=True)
            save_json(args.output / "result.json", result)
        del model, optimizer, scaler
        torch.cuda.empty_cache()
    control, candidate = (result["variants"][v] for v in ["augmentation_control", "region_consistency"])
    result["sample_orders_equal"] = control["sample_order_sha256"] == candidate["sample_order_sha256"]
    result["augmentations_equal"] = control["augmentation_counts"] == candidate["augmentation_counts"]
    result["comparison_pp"] = {
        condition: {metric: 100 * (candidate["evaluations"][condition][metric] - control["evaluations"][condition][metric])
                    for metric in ["ap", "ap50", "ap_small"]}
        for condition in control["evaluations"]
    }
    result["complete"] = True
    save_json(args.output / "result.json", result)
    print(f"Saved {args.output / 'result.json'}", flush=True)


if __name__ == "__main__":
    main()
