"""SAM 3 semantic text and box prompts reuse one embedding within a request."""
import numpy as np
import torch

from server import ml, tiling
from server.ensemble import iou

_predictor = None


def available():
    return not ml.NO_MODELS and ml.sam3_available()


def _box(row, size):
    x1, y1, x2, y2 = row[:4]
    x, y = max(0, x1), max(0, y1)
    return [round(x, 2), round(y, 2), round(min(size[0], x2)-x, 2), round(min(size[1], y2)-y, 2)]


def _proposal(example, bbox, score, source):
    return dict(class_name=example["class_name"], bbox=bbox, confidence=None,
                meta=dict(engine="sam3_example", via=source, reference_id=example["image_id"],
                          reference_bbox=example["bbox"], proposed_bbox=bbox,
                          proposed_class=example["class_name"], quality=round(score, 4)))


@torch.inference_mode()
def propose(image, refs, prompts, anchors, use_text):
    """Only query represented classes. Never combine boxes from unrelated classes."""
    global _predictor
    if not available():
        raise ml.ModelsDisabled("SAM 3 예시 검색을 사용할 수 없습니다")
    if not use_text and not anchors:
        return [], []
    with ml._infer_lock:
        if _predictor is None:
            with ml.model_load("sam3"):
                from ultralytics.models.sam.predict import SAM3SemanticPredictor
                predictor = SAM3SemanticPredictor(overrides={
                    **ml.SAM3_OVERRIDES, "imgsz": 560, "device": ml.DEVICE})
                predictor.setup_model(verbose=False)
                _predictor = predictor
        model = _predictor
        # Bound mask memory even for very large uploaded photos.
        small = image.copy()
        small.thumbnail((1024, 1024))
        sx, sy = image.width / small.width, image.height / small.height
        text, refined = [], []
        try:
            model.set_image(small)

            def query(**kwargs):
                masks, boxes = model.inference_features(model.features, small.size[::-1], **kwargs)
                for idx, row in enumerate(boxes.cpu().tolist()):
                    box = _box(row, small.size)
                    if min(box[2:]) < 2:
                        continue
                    yield [round(v * s, 2) for v, s in zip(box, (sx, sy, sx, sy))], row[4], int(row[5]), masks[idx]

            if use_text:
                names = list(refs)
                for box, score, index, _ in query(text=[prompts.get(n) or n for n in names]):
                    if score >= .45:
                        text.append(_proposal(refs[names[index]], box, score, "text"))
            for d in anchors:
                x, y, w, h = d["bbox"]
                prompt = np.asarray([[x/sx, y/sy, (x+w)/sx, (y+h)/sy]], dtype=np.float32)
                best = None
                for box, score, _, mask in query(bboxes=prompt):
                    overlap = iou(d["bbox"], box)
                    if score >= .65 and overlap >= .4 and (not best or overlap * score > best[0]):
                        best = overlap * score, mask, score
                if best:
                    _, mask, score = best
                    ys, xs = np.nonzero(mask.cpu().numpy())
                    if len(xs):
                        boundary = [round(float(v), 2) for v in (xs.min()*sx, ys.min()*sy,
                                    (xs.max()-xs.min()+1)*sx, (ys.max()-ys.min()+1)*sy)]
                        if min(boundary[2:]) >= 2 and iou(boundary, d["bbox"]) >= .4:
                            ref = dict(image_id=d["meta"]["reference_id"], bbox=d["meta"]["reference_bbox"],
                                       class_name=d["class_name"])
                            refined.append(_proposal(ref, boundary, score, d["meta"]["engine"]))
        finally:
            model.reset_image()
        return tuple(tiling.drop_frame_filling(items, *image.size) for items in (text, refined))
