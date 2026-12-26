"""Local, read-only DeepPCB comparison: .venv/bin/python -m scripts.eval_project_examples"""
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from PIL import Image

from server import examples, ml
from server.ensemble import iou

ROOT = Path("data/deeppcb/PCBData")
CLASSES = {"5": "copper", "6": "pinhole"}


def sample(line):
    image, label = line.split()
    return ROOT / image.replace(".jpg", "_test.jpg"), ROOT / label


def truth(path):
    boxes = []
    for line in path.read_text().splitlines():
        x, y, right, bottom, kind = line.split()
        if kind in CLASSES:
            bbox = [int(x), int(y), int(right)-int(x), int(bottom)-int(y)]
            boxes.append({"bbox": bbox, "class_name": CLASSES[kind]})
    return boxes


def dataset():
    train = (ROOT/"trainval.txt").read_text().splitlines()
    test = (ROOT/"test.txt").read_text().splitlines()
    seen = {l.split("/")[0] for l in train}
    # Leave entire acquisition groups outside the example pool.
    targets = [sample(l) for l in test if l.split("/")[0] not in seen]
    seeds = []
    for i, line in enumerate(train[:examples.MAX_IMAGES]):
        path, labels = sample(line)
        seeds.append((path, [{**b, "image_id": i+1, "file_name": path.name}
                             for b in truth(labels)][::-1]))
    return seeds[::-1], targets


def score(preds, labels, threshold):
    remaining = list(labels)
    counts = Counter()
    for pred in preds:
        options = [(iou(pred["bbox"], gt["bbox"]), i) for i, gt in enumerate(remaining)
                   if gt["class_name"] == pred["class_name"]]
        best, index = max(options, default=(0, -1))
        if best >= threshold:
            remaining.pop(index)
            counts["accepted"] += 1
        else:
            counts["ignored"] += 1
    counts["drawn"] += len(remaining)
    return counts


def main():
    torch.set_num_threads(2)
    seeds, targets = dataset()
    print("Seeds:", len(seeds), sum(len(group) for _, group in seeds),
          "Targets:", Counter(p.parents[1].name for p, _ in targets), flush=True)
    ref = Image.open(seeds[0][0]).convert("RGB")
    for mode in ("single", "shape_one", "shape"):
        counts = {threshold: Counter() for threshold in (.5, .75)}
        times = []
        for path, gt_path in targets:
            target = Image.open(path).convert("RGB")
            start = perf_counter()
            if mode == "single":
                preds = examples.merge(ml.transfer_boxes(ref, target, seeds[0][1][0]), [])[:5]
            else:
                sources = seeds[:1] if mode == "shape_one" else seeds
                preds = examples.merge(examples.search(target, sources, mode)[0], [])
            times.append(perf_counter() - start)
            # Target labels are read only after generation. They never feed back into the pool.
            for threshold, total in counts.items():
                total.update(score(preds, truth(gt_path), threshold))
        print(mode, counts, "median ms", round(median(times)*1000, 2), flush=True)


if __name__ == "__main__":
    main()
