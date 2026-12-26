"""Read-only smoke benchmark: .venv/bin/python -m scripts.eval_transfer (no app database)."""
from pathlib import Path
from time import perf_counter

import torch
from PIL import Image

from server import ml, tiling
from server.ensemble import iou


def coco(stem):
    root = Path("data/coco128")
    image = Image.open(root / "images/train2017" / f"{stem}.jpg").convert("RGB")
    path = root / "labels/train2017" / f"{stem}.txt"
    boxes = []
    for line in path.read_text().splitlines() if path.exists() else []:
        cls, cx, cy, w, h = map(float, line.split())
        if cls == 0:
            boxes.append([(cx-w/2)*image.width, (cy-h/2)*image.height,
                          w*image.width, h*image.height])
    return image, boxes


def pcb(line):
    root = Path("data/deeppcb/PCBData")
    image_path, labels = line.split()
    image = Image.open(root / image_path.replace(".jpg", "_test.jpg")).convert("RGB")
    boxes = []
    for label in (root / labels).read_text().splitlines():
        x, y, x2, y2, cls = map(int, label.split())
        if cls == 1:
            boxes.append([x, y, x2-x, y2-y])
    return image, boxes


def evaluate(name, load, seed, targets):
    reference, labels = load(seed)
    example = {"image_id": 0, "class_name": name, "bbox": max(labels, key=lambda b: b[2]*b[3])}
    hits = predictions = objects = 0
    elapsed = []
    for target in targets:
        image, truth = load(target)
        objects += len(truth)
        start = perf_counter()
        dets = tiling.merge_nms(ml.transfer_boxes(reference, image, example))[:5]
        elapsed.append(perf_counter() - start)
        predictions += len(dets)
        for det in dets:
            if not truth:
                break
            scores = [iou(det["bbox"], box) for box in truth]
            if max(scores) >= 0.5:
                hits += 1
                truth.pop(scores.index(max(scores)))
    print(name, "seed:", seed, "images:", len(targets), "GT:", objects, "TP:", hits,
          "FP:", predictions-hits, "FN:", objects-hits,
          "median ms:", round(1000*sorted(elapsed)[len(targets)//2]), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    seed = "000000000165"
    stems = sorted(p.stem for p in Path("data/coco128/images/train2017").glob("*.jpg"))
    evaluate("person", coco, seed, [s for s in stems if s != seed])
    lines = Path("data/deeppcb/PCBData/trainval.txt").read_text().splitlines()
    first = next(line for line in lines if pcb(line)[1])
    evaluate("open", pcb, first, [line for line in lines if line != first][:50])
