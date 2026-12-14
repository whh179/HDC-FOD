"""Train, evaluate, or fold the HDC-FOD detector."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision.models.detection import RetinaNet_ResNet50_FPN_Weights

from fod_c2_tuning import build_c2_tuned
from fod_deconv import DE_PREFIX
from fod_detail_gain import build_gain_candidate
from fod_foreground_p2 import PREFIX
from fod_region_classifier import RegionClassifier, region_classification_loss
from make_foda_dfine_degradations import degrade
from pilot_retinanet_fod_semantic_consistency import corrupt
from retinanet_fod_reproduction import build_model
from run_retinanet_fod_pilot import FODDataset, collate, cpu_state, save_json


CONDITIONS = ("clean", "blur", "lowlight", "occlusion")
VARIANT = "deconv_gain15_c2_tune"
SIZE = 480


def detector(configuration, classes, folded=False):
    if configuration == "M3":
        return build_gain_candidate(classes, SIZE, variant=VARIANT, deploy=folded)
    if configuration == "M2":
        return build_c2_tuned(classes, SIZE)
    return build_model("paper", classes, SIZE)


def train(args):
    data = FODDataset(args.annotations, args.images, train=True)
    if not len(data):
        raise ValueError("The training split is empty.")
    classes = len(data.category_ids)
    torch.manual_seed(42)
    if args.parent:
        parent = torch.load(args.parent, map_location="cpu", weights_only=True)
        if parent["category_ids"] != data.category_ids:
            raise ValueError("The parent checkpoint and training split use different categories.")
        model = detector(args.configuration, classes)
        missing, unexpected = model.load_state_dict(parent["model"], strict=False)
        if unexpected or set(missing) != {key for key in model.state_dict() if key.startswith(PREFIX)}:
            raise ValueError("Expected the shared parent checkpoint without the P2 pathway.")
    else:
        weights = RetinaNet_ResNet50_FPN_Weights.COCO_V1.get_state_dict(progress=True)
        baseline = build_model("paper", classes, SIZE, coco_state=weights)
        if args.configuration in ("M2", "M3"):
            model = detector(args.configuration, classes)
            missing, unexpected = model.load_state_dict(baseline.state_dict(), strict=False)
            if unexpected or any(not key.startswith(PREFIX) for key in missing):
                raise ValueError("COCO initialization did not match the architecture.")
        else:
            model = baseline
        del weights, baseline

    device = torch.device(args.device)
    model.to(device).train()
    head, cache, hooks = None, {}, []
    if args.configuration != "M0":
        torch.manual_seed(4042)
        head = RegionClassifier(classes).to(device).train()
        hooks = [
            model.transform.register_forward_hook(lambda _m, _i, out: cache.update(targets=out[1])),
            model.backbone.register_forward_hook(lambda _m, _i, out: cache.update(p3=out["0"])),
        ]
    common = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith(PREFIX)]
    detail = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith(PREFIX)]
    optimizers = [torch.optim.SGD(common, lr=.0005, momentum=.9, weight_decay=.0005)]
    if head is not None:
        optimizers.append(torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.0005))
    if detail:
        optimizers.append(torch.optim.AdamW(detail, lr=.001, weight_decay=.0005))
    parameters = common + detail + (list(head.parameters()) if head is not None else [])
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=512)
    args.output.mkdir(parents=True, exist_ok=False)
    step, epoch = 0, 0
    with (args.output / "training.jsonl").open("w", encoding="utf-8") as log:
        while step < args.steps:
            data.epoch = epoch
            loader = DataLoader(data, batch_size=args.batch_size, shuffle=True, collate_fn=collate,
                                generator=torch.Generator().manual_seed(2042 + epoch))
            for images, targets, ids in loader:
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
                batch = [corrupt(im.to(device), target, ident)[0]
                         for im, target, ident in zip(images, targets, ids)]
                for optimizer in optimizers:
                    optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                    detection = sum(model(batch, targets).values())
                    auxiliary = (region_classification_loss(cache["p3"], cache["targets"], targets, head)[0]
                                 if head is not None else detection.new_zeros(()))
                    loss = detection + .05 * auxiliary
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss at step {step + 1}")
                scaler.scale(loss).backward()
                for optimizer in optimizers:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(parameters, 10., error_if_nonfinite=True)
                for optimizer in optimizers:
                    scaler.step(optimizer)
                scaler.update()
                cache.clear()
                step += 1
                row = dict(step=step, loss=float(loss.detach()), detection=float(detection.detach()),
                           auxiliary=float(auxiliary.detach()))
                log.write(json.dumps(row) + "\n")
                if step == 1 or step % 50 == 0 or step == args.steps:
                    log.flush()
                    print(f"{args.configuration} {step}/{args.steps}: {row['loss']:.5f}", flush=True)
                if step == args.steps:
                    break
            epoch += 1
    for hook in hooks:
        hook.remove()
    state = dict(model=cpu_state(model), category_ids=data.category_ids, configuration=args.configuration,
                 input_size=SIZE, DEConv_folded=False, steps=step)
    if head is not None:
        state["auxiliary_head"] = cpu_state(head)
    torch.save(state, args.output / "last.pth")


def fold(args):
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if state.get("configuration", "M3") != "M3" or state.get("DEConv_folded"):
        raise ValueError("Expected an unfolded M3 checkpoint.")
    classes = len(state["category_ids"])
    model = detector("M3", classes)
    model.load_state_dict(state["model"], strict=True)
    model.to(args.device)
    with torch.no_grad():
        weight, bias = model.backbone.fpn.small_detail_p2.deconv.equivalent_kernel()
    folded = {k: v for k, v in state["model"].items() if not k.startswith(DE_PREFIX)}
    folded.update({DE_PREFIX + "weight": weight.cpu(), DE_PREFIX + "bias": bias.cpu()})
    detector("M3", classes, folded=True).load_state_dict(folded, strict=True)
    with args.output.open("xb") as file:
        torch.save(dict(model=folded, category_ids=state["category_ids"],
                        configuration="M3", input_size=SIZE, DEConv_folded=True), file)


def make_views(args):
    annotation = json.loads(args.annotations.read_text(encoding="utf-8"))
    boxes = defaultdict(list)
    for row in annotation["annotations"]:
        boxes[row["image_id"]].append(row["bbox"])
    args.output.mkdir(parents=True, exist_ok=False)
    for condition in CONDITIONS[1:]:
        folder = args.output / condition
        folder.mkdir()
        for row in annotation["images"]:
            name = Path(row["file_name"])
            with Image.open(args.images / name) as raw:
                image = degrade(raw.convert("RGB"), condition, boxes[row["id"]])
                dest = folder / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                image.save(dest, format="JPEG", quality=95)
        print(f"{condition}: {len(annotation['images'])} images")


def evaluate(args):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from torchvision.ops import nms

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    data = FODDataset(args.annotations, args.images)
    categories = state["category_ids"]
    if args.single_class and len(data.category_ids) != 1:
        raise ValueError("Single-class evaluation requires exactly one evaluation category.")
    if not args.single_class and data.category_ids != categories:
        raise ValueError("Evaluation categories do not match the checkpoint.")
    configuration = args.configuration or state.get("configuration", "M3")
    model = detector(configuration, len(categories), state.get("DEConv_folded", False))
    model.load_state_dict(state["model"], strict=True)
    model.to(args.device).eval()
    args.output.mkdir(parents=True, exist_ok=False)
    conditions = CONDITIONS if args.views else ("clean",)
    results = {}
    for condition in conditions:
        data.images = args.images if condition == "clean" else args.views / condition
        predictions = []
        with torch.inference_mode():
            for images, _, ids in DataLoader(data, batch_size=args.batch_size, collate_fn=collate):
                shapes = [im.shape[-2:] for im in images]
                batch = [im.to(args.device) for im in images]
                if not args.native_resize:
                    batch = [F.interpolate(im[None], size=(SIZE, SIZE), mode="bilinear",
                                           align_corners=False, antialias=True)[0] for im in batch]
                for ident, (height, width), row in zip(ids, shapes, model(batch)):
                    boxes, scores, labels = (row[k] for k in ("boxes", "scores", "labels"))
                    keep = torch.where(scores >= .005)[0]
                    keep = keep[torch.argsort(scores[keep], descending=True, stable=True)[:100]]
                    if args.single_class:
                        keep = keep[nms(boxes[keep], scores[keep], .5)]
                    boxes = boxes[keep].cpu()
                    if not args.native_resize:
                        # Divide by the forward scale, as in the saved source-domain comparison.
                        boxes[:, 0::2].div_(SIZE / width).clamp_(0, width)
                        boxes[:, 1::2].div_(SIZE / height).clamp_(0, height)
                    for box, score, label in zip(boxes.tolist(), scores[keep].tolist(), labels[keep].tolist()):
                        x, y, x2, y2 = box
                        if x2 > x and y2 > y:
                            category = data.category_ids[0] if args.single_class else categories[label]
                            predictions.append(dict(image_id=ident, category_id=category, score=score,
                                                    bbox=[x, y, x2 - x, y2 - y]))
        save_json(args.output / f"predictions_{condition}.json", predictions)
        truth = COCO(str(args.annotations))
        if predictions:
            detected = truth.loadRes(predictions)
        else:
            detected = COCO()
            detected.dataset = {**truth.dataset, "annotations": []}
            detected.createIndex()
        scorer = COCOeval(truth, detected, "bbox")
        scorer.evaluate()
        scorer.accumulate()
        scorer.summarize()
        results[condition] = dict(zip(("AP", "AP50", "AP75", "APsmall"), map(float, scorer.stats[:4])))
    if args.views:
        metric = "AP50" if args.single_class else "APsmall"
        results["three_degradation_mean"] = {metric: sum(results[c][metric] for c in CONDITIONS[1:]) / 3}
    save_json(args.output / "metrics.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for name, entry in [("train", train), ("views", make_views), ("evaluate", evaluate), ("fold", fold)]:
        command = sub.add_parser(name)
        command.set_defaults(entry=entry)
        command.add_argument("--output", type=Path, required=True)
        if name != "fold":
            command.add_argument("--annotations", type=Path, required=True)
            command.add_argument("--images", type=Path, required=True)
        if name != "views":
            command.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        if name in ("train", "evaluate"):
            command.add_argument("--configuration", choices=("M0", "M1", "M2", "M3"),
                                 default="M3" if name == "train" else None)
            command.add_argument("--batch-size", type=int, default=4)
        if name == "train":
            command.add_argument("--parent", type=Path, help="Shared FOD-A parent checkpoint")
            command.add_argument("--steps", type=int, default=800)
        if name in ("fold", "evaluate"):
            command.add_argument("--checkpoint", type=Path, required=True)
        if name == "evaluate":
            command.add_argument("--views", type=Path)
            command.add_argument("--native-resize", action="store_true")
            command.add_argument("--single-class", action="store_true")
    args = parser.parse_args()
    if getattr(args, "steps", 1) < 1 or getattr(args, "batch_size", 1) < 1:
        parser.error("--steps and --batch-size must be positive")
    torch.set_num_threads(4)
    args.entry(args)


if __name__ == "__main__":
    main()
