"""프로젝트 예시 검색. 가중치를 바꾸지 않으며, 검수 이전의 사진만 검색한다."""
from dataclasses import dataclass
from math import log

import cv2
import numpy as np
from PIL import Image

from server import ml, tiling
from server.ensemble import iou


MAX_IMAGES = 6
MAX_BOXES = 24
MAX_PROMPTS = 3
MAX_RESULTS = 8


@dataclass(frozen=True)
class Spot:
    dark: bool
    x: int
    y: int
    w: int
    h: int
    area: int

    @property
    def fill(self):
        return self.area / (self.w * self.h)


def spots(image):
    """고대비 이진 영상에 한정. 일반 사진의 무늬를 독립된 물체로 오인하지 않는다."""
    if max(image.size) > 4096:
        return []
    gray = np.asarray(image.convert("L"))
    if np.mean((gray > 32) & (gray < 223)) > 0.08:
        return []
    mask = (gray >= 128).astype(np.uint8)
    found = []
    limit = min(image.size) * 0.12
    for dark in (True, False):
        count, _, stats, _ = cv2.connectedComponentsWithStats(1-mask if dark else mask)
        if count > 4096:
            return []
        for row in stats[1:]:
            x, y, w, h, area = map(int, row)
            if x == 0 or y == 0 or x+w == image.width or y+h == image.height:
                continue
            if area >= 6 and min(w, h) >= 2 and max(w, h) <= limit:
                found.append(Spot(dark, x, y, w, h, area))
    return found


def describe(components, example):
    """박스 안에 온전히 들어온 한 점만 사용. 여백도 사용자가 그린 크기에서 얻는다."""
    x, y, w, h = example["bbox"]
    inside = [s for s in components if s.x >= x and s.y >= y and s.x+s.w <= x+w
              and s.y+s.h <= y+h and s.w >= 0.12*w and s.h >= 0.12*h]
    if len(inside) != 1:
        return None
    s = inside[0]
    if abs(s.x + s.w/2 - x - w/2) > w*.2 or abs(s.y + s.h/2 - y - h/2) > h*.2:
        return None
    return s, example


def distance(a, b):
    if a.dark != b.dark:
        return float("inf")
    return (abs(log(a.w/b.w)) + abs(log(a.h/b.h))
            + abs(log(a.area/b.area)) * .5 + abs(a.fill-b.fill))


def match_spots(image, templates, components=None):
    """가까운 예시의 종류와 여백을 사용한다. 모양 점수는 확률이 아니다."""
    results = []
    for candidate in (spots(image) if components is None else components):
        neighbors = sorted(((distance(candidate, s), s, ex) for s, ex in templates),
                           key=lambda match: match[0])
        if not neighbors or neighbors[0][0] > 1.3:
            continue
        dist, _, example = neighbors[0]
        name = example["class_name"]
        if any(d <= dist + .25 and ex["class_name"] != name for d, _, ex in neighbors):
            continue
        support = [(s, ex) for d, s, ex in neighbors if d <= 1.3 and ex["class_name"] == name][:3]
        dx, dy = np.median([[(ex["bbox"][2]-s.w)/2, (ex["bbox"][3]-s.h)/2]
                            for s, ex in support], axis=0)
        left, top = max(0, candidate.x-dx), max(0, candidate.y-dy)
        right = min(image.width, candidate.x+candidate.w+dx)
        bottom = min(image.height, candidate.y+candidate.h+dy)
        bbox = [float(v) for v in (left, top, right-left, bottom-top)]
        results.append({
            "class_name": name, "bbox": bbox, "confidence": None,
            "meta": {"engine": "shape", "reference_id": example["image_id"],
                     "reference_bbox": example["bbox"], "proposed_bbox": bbox,
                     "proposed_class": name, "distance": round(dist, 4),
                     "support": list(dict.fromkeys(ex["image_id"] for _, ex in support))},
        })
    return sorted(results, key=lambda d: d["meta"]["distance"])


def search(target, sources, mode, *, prepared=None):
    """sources: [(파일 경로, 이 사진의 승인 예시 목록)]. 같은 사진은 한 번만 연다."""
    results, used, missing = [], [], 0
    templates, prompts = [], []
    use_model = mode == "auto" and ml.transfer_available()
    for path, group in sources:
        try:
            with Image.open(path) as raw:
                source = raw.convert("RGB")
        except OSError:
            missing += 1
            continue
        components = spots(source) if source.size == target.size else []
        pending = []
        for ex in group:
            template = describe(components, ex)
            if template:
                templates.append(template)
                used.append({**ex, "engine": "shape"})
            elif use_model:
                pending.append(ex)
        # 같은 사진의 두 번째 박스보다 다른 사진의 첫 번째 박스를 우선한다.
        # 참조 원본도 최대 MAX_PROMPTS장만 메모리에 남긴다.
        if pending and len(prompts) < MAX_PROMPTS:
            prompts.append((source, pending))
    if templates:
        results.extend(match_spots(target, templates, prepared() if prepared else None))
    selected = [(source, group[i]) for i in range(MAX_PROMPTS)
                for source, group in prompts if i < len(group)]
    for source, ex in selected[:MAX_PROMPTS]:
        results.extend(ml.transfer_boxes(source, target, ex))
        used.append({**ex, "engine": "yoloe"})
    return results, used, missing


def merge(results, labels):
    results, _ = tiling.suppress_trusted_overlaps(results, labels)
    # 모양 거리와 모델 점수는 단위가 다르다. 같은 방식 안에서만 정렬한다.
    kept = []
    for det in sorted(results, key=lambda d: -(d["confidence"] or 0)):
        if any(iou(det["bbox"], other["bbox"]) >= .5 for other in kept):
            continue
        kept.append(det)
        if len(kept) == MAX_RESULTS:
            break
    return kept
