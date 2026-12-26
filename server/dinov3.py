"""Frozen DINOv3 patch retrieval. No class-specific rules, training or network access."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
import torch
from PIL import Image

from server import ml, tiling

WEIGHTS = Path(__file__).resolve().parents[1] / "models/dinov3_vits16.safetensors"
CHECKSUM = "2a1ec16ae28ffa07bc0ead0241ee7df9fc26451fe6f9f839b7b3afa0a906b040"
PATCH = 16
LONG_SIDE = 640
_lock = Lock()


def available():
    return not ml.NO_MODELS and WEIGHTS.is_file()


@lru_cache(maxsize=1)
@ml.model_load("dinov3")
def _model(version):
    import timm
    from safetensors.torch import load_file

    if sha256(WEIGHTS.read_bytes()).hexdigest() != CHECKSUM:
        raise ml.ModelsDisabled("DINOv3 가중치가 손상됐거나 지원하지 않는 파일입니다")
    model = timm.create_model("vit_small_patch16_dinov3.lvd1689m", pretrained=False)
    model.load_state_dict(load_file(str(WEIGHTS)))
    return model.requires_grad_(False).eval()


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)


@torch.inference_mode()
def features(image, version):
    """The grid covers the entire image, including its edges. No crop or padding."""
    model = _model(version)
    cols, rows = (max(1, round(v * LONG_SIDE / max(image.size) / PATCH)) for v in image.size)
    scaled = image.resize((cols * PATCH, rows * PATCH), Image.Resampling.BICUBIC)
    pixels = torch.from_numpy(np.array(scaled)).float() / 255
    cfg = model.pretrained_cfg
    pixels = (pixels - torch.tensor(cfg["mean"])) / torch.tensor(cfg["std"])
    tokens = model.forward_features(pixels.permute(2, 0, 1).unsqueeze(0))
    patches = tokens[0, model.num_prefix_tokens:].reshape(rows, cols, -1)
    return _unit(patches.numpy())


@lru_cache(maxsize=12)
def _reference(path, stamp, version):
    # Cache pixels' features only. Always re-select boxes from the current review.
    with Image.open(path) as raw:
        return features(raw.convert("RGB"), version), raw.size


def _prototype(grid, size, example):
    """Contrast foreground with a local ring. Sub-patch boxes use the nearest cell."""
    rows, cols = grid.shape[:2]
    x, y, w, h = example["bbox"]
    if w <= 0 or h <= 0 or x >= size[0] or y >= size[1] or x+w <= 0 or y+h <= 0:
        return None
    cx, cy = (x + w/2) * cols/size[0], (y + h/2) * rows/size[1]
    width, height = w * cols/size[0], h * rows/size[1]
    ys, xs = np.mgrid[:rows, :cols] + .5
    dx, dy = np.abs(xs-cx), np.abs(ys-cy)
    box = (dx <= max(.5, width/2)) & (dy <= max(.5, height/2))
    outer = (dx <= width + 3) & (dy <= height + 3)
    if not box.any() or not (outer & ~box).any():
        return None
    fg = _unit(grid[box].mean(0))
    bg = _unit(grid[outer & ~box].mean(0))
    if fg @ bg > .985:  # little evidence that the annotated area differs from its background
        return None
    return fg, _unit(fg-bg), (width, height), example


def _regions(heat, peaks, prototypes, size):
    """Bound connected high-similarity regions in input pixels, not resized pixels."""
    rows, cols = heat.shape
    peak = float(heat.max())
    if peak < .23:
        return []
    scale = 4
    up = cv2.resize(heat, (cols * scale, rows * scale), interpolation=cv2.INTER_LINEAR)
    mask = (up >= max(.11, peak * .50)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    results = []
    for idx in range(1, count):
        x, y, w, h, area = map(int, stats[idx])
        if area < scale**2 // 2:
            continue
        crop = np.where(labels[y:y+h, x:x+w] == idx, up[y:y+h, x:x+w], -1.)
        py, px = np.unravel_index(crop.argmax(), crop.shape)
        val = float(crop[py, px])
        if val < .21:
            continue
        k = peaks[(y+py)//scale, (x+px)//scale]
        _, _, (rw, rh), ex = prototypes[k]
        # Stabilize dimensions when the region spans just a few patches.
        bw, bh = w / scale, h / scale
        if max(rw, rh, bw, bh) <= 4:
            bw, bh = .25*bw + .75*rw, .25*bh + .75*rh
        cx, cy = (x + w/2)/scale, (y + h/2)/scale
        x1, x2 = max(0., cx-bw/2), min(cols, cx+bw/2)
        y1, y2 = max(0., cy-bh/2), min(rows, cy+bh/2)
        box = [round(a, 2) for a in (x1*size[0]/cols, y1*size[1]/rows,
                                      (x2-x1)*size[0]/cols, (y2-y1)*size[1]/rows)]
        if min(box[2:]) < 2:
            continue
        results.append(dict(
            class_name=ex["class_name"], bbox=box, confidence=None,
            meta=dict(engine="dinov3", reference_id=ex["image_id"], reference_bbox=ex["bbox"],
                      proposed_bbox=box, proposed_class=ex["class_name"], similarity=round(val, 4))))
    return results


def match(grid, size, prototypes):
    """Use one scoring rule for every class and domain. Scores are not probabilities."""
    fg = np.stack([p[0] for p in prototypes])
    direction = np.stack([p[1] for p in prototypes])
    affinity = grid @ fg.T
    contrast = grid @ direction.T
    scores = .65*contrast + .35*(affinity - .40)
    results = []
    names = [p[3]["class_name"] for p in prototypes]
    for name in dict.fromkeys(names):
        indices = np.flatnonzero(np.array(names) == name)
        group = scores[..., indices]
        peaks = indices[group.argmax(axis=-1)]
        heat = group.max(axis=-1)
        if len(indices) > 1:
            top = min(3, len(indices))
            support = np.partition(group, -top, axis=-1)[..., -top:].mean(axis=-1)
            heat = .65*heat + .35*support
        results.extend(_regions(heat, peaks, prototypes, size))
    results.sort(key=lambda r: -r["meta"]["similarity"])
    return tiling.drop_frame_filling(results, *size)


def try_prepare(image, version):
    # Never queue speculative work behind a real search or cold-start a model.
    if not _lock.acquire(blocking=False):
        return None
    try:
        if not _model.cache_info().currsize or version != WEIGHTS.stat().st_mtime_ns:
            return None
        return features(image, version)
    finally:
        _lock.release()


def _prototypes(sources, version):
    result, missing = [], 0
    for path, group in sources:
        try:
            grid, size = _reference(path, path.stat().st_mtime_ns, version)
        except OSError:
            missing += 1
            continue
        for ex in group:
            p = _prototype(grid, size, ex)
            if p is not None:
                result.append(p)
    return result, missing


def _similarity(query, references):
    return max((.65 * float(query[0] @ r[0]) + .35 * float(query[1] @ r[1])
                for r in references if r[3]["class_name"] == query[3]["class_name"]), default=-1.)


def contrast_filter(rows, grid, size, positives, negatives):
    """Require a clear same-class negative match; abstain on ambiguous regions."""
    kept = []
    for row in rows:
        query = _prototype(grid, size, row)
        if query is not None:
            bad = _similarity(query, negatives)
            good = _similarity(query, positives)
            if good > -1 and bad >= .55 and bad > good + .05:
                continue
        kept.append(row)
    return kept


def search(target, sources, *, prepared=None, evidence=None, report=None):
    if not available():
        raise ml.ModelsDisabled("DINOv3 사용 설정과 models/dinov3_vits16.safetensors 파일을 확인하세요")
    with _lock:
        version = WEIGHTS.stat().st_mtime_ns
        prototypes, missing = _prototypes(sources, version)
        if not prototypes:
            return [], [], missing
        if evidence:
            confirmed, lost = _prototypes(evidence[0], version)
            negatives, lost_neg = _prototypes(evidence[1], version)
            missing += lost + lost_neg
        target_grid = prepared() if prepared is not None else None
        if target_grid is None:
            target_grid = features(target, version)
    rows = match(target_grid, target.size, prototypes)
    if evidence:
        before = len(rows)
        rows = contrast_filter(rows, target_grid, target.size, prototypes + confirmed, negatives)
        if report is not None:
            report.update(positives=len(prototypes) + len(confirmed), negatives=len(negatives),
                          suppressed=before - len(rows))
    used = [{**p[3], "engine": "dinov3"} for p in prototypes]
    return rows, used, missing
