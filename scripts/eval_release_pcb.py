"""번들 PCB 모델을 DeepPCB 로컬 10장 또는 공개 test.txt 500장에서 재평가한다.

학습 val 점수와 실제 운용 임계값 점수를 섞지 않도록 두 값을 함께 출력한다.
실행: .venv/bin/python scripts/eval_release_pcb.py --split test --device cpu
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import supervision as sv
from supervision.metrics import MeanAveragePrecision
from ultralytics import YOLO

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from scripts.dogfood_pcb import CLASSES, PCB, N_EVAL, N_SEED, collect_samples, parse_gt  # noqa: E402


def test_samples(root):
    """DeepPCB 목록에는 _test 접미사가 없고 원본 파일에는 붙어 있다."""
    pairs = []
    for line in (root / "test.txt").read_text().splitlines():
        if not line.strip():
            continue
        image, annotation = line.split()
        path = root / image
        pair = (path.with_name(path.stem + "_test.jpg"), root / annotation)
        if path.stem != pair[1].stem or not all(p.is_file() for p in pair):
            raise ValueError(f"DeepPCB 이미지·정답 쌍을 확인하세요: {line}")
        pairs.append(pair)
    if len(pairs) != 500 or len({img for img, _ in pairs}) != 500:
        raise ValueError("원본 test.txt의 서로 다른 이미지 500장이 필요합니다")
    return pairs


def review_counts(pred, target, *, per_class=None):
    """같은 클래스, IoU ≥ 0.5인 정답을 점수순으로 한 번씩만 매칭한다.

    정답과 맞지 않으면 삭제+추가로 센다. 실제 편집 횟수나 소요 시간은 아니다.
    """
    overlaps = sv.box_iou_batch(pred.xyxy, target.xyxy)
    available = np.ones(len(target), dtype=bool)
    matched_by_class = {}
    for i in np.argsort(-pred.confidence, kind="stable"):
        valid = available & (pred.class_id[i] == target.class_id) & (overlaps[i] >= .5)
        if valid.any():
            available[np.argmax(np.where(valid, overlaps[i], -1))] = False
            category = pred.class_id[i]
            matched_by_class[category] = matched_by_class.get(category, 0) + 1
    if per_class is not None:
        for category, counts in per_class.items():
            counts["matched"] += matched_by_class.get(category, 0)
            counts["detections"] += int(np.count_nonzero(pred.class_id == category))
            counts["ground_truth"] += int(np.count_nonzero(target.class_id == category))
    missing = int(available.sum())
    matched = len(target) - missing
    return matched, len(pred) - matched, missing


def threshold_sweep(source, targets, names):
    """같은 NMS 결과에서 후보선만 바꾼다. 클래스마다 오탐과 누락을 재구성할 수 있다."""
    rows = []
    for step in range(1, 17):
        conf = step / 20
        counts = {k: {"matched": 0, "detections": 0, "ground_truth": 0} for k in names}
        for (boxes, classes, confs), target in zip(source, targets, strict=True):
            keep = confs >= conf
            pred = _detections(boxes[keep], classes[keep], confs[keep])
            review_counts(pred, target, per_class=counts)
        rows.append({"conf": conf, "classes": {names[k]: row for k, row in counts.items()}})
    return rows


def _detections(boxes, class_ids, confidence=None):
    kw = {
        "xyxy": np.asarray(boxes, dtype=float).reshape(-1, 4),
        "class_id": np.asarray(class_ids, dtype=int).reshape(-1),
    }
    if confidence is not None:
        kw["confidence"] = np.asarray(confidence, dtype=float).reshape(-1)
    return sv.Detections(**kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["sample", "test"], default="sample")
    ap.add_argument("--sweep", action="store_true", help="검출 기준별·클래스별 검수량 출력")
    ap.add_argument("--model", default=ROOT / "release/pcb_defect_yolo11n_map50_0.738.pt",
                    type=Path)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--operating-conf", default=0.30, type=float)
    ap.add_argument("--recall-conf", default=0.10, type=float)
    args = ap.parse_args()

    if not (PCB / "test.txt").is_file() and (args.split == "test" or not PCB.is_dir()):
        raise SystemExit("DeepPCB를 data/deeppcb에 준비하세요 (release/README.md 참고)")
    samples = (test_samples(PCB) if args.split == "test"
               else collect_samples()[N_SEED:N_SEED + N_EVAL])
    if args.split == "sample" and len(samples) != N_EVAL:
        raise SystemExit(f"DeepPCB 홀드아웃 부족: {len(samples)}/{N_EVAL}")
    model = YOLO(str(args.model))
    name_to_id = {name: i for i, name in model.names.items()}
    if set(name_to_id) != set(CLASSES.values()):
        raise SystemExit("DeepPCB 6개 클래스와 모델 클래스가 다릅니다")
    # 첫 호출의 그래프/디바이스 초기화 시간을 한 프로필에만 떠넘기지 않는다.
    model.predict(str(samples[0][0]), conf=0.30, max_det=300,
                  device=args.device, verbose=False, save=False)

    def predict(augment=False):
        raw = []
        started = time.time()
        for start in range(0, len(samples), 10):
            results = model.predict(
                [str(p) for p, _ in samples[start:start + 10]], conf=0.001,
                max_det=300, device=args.device, verbose=False, save=False, augment=augment)
            for result in results:
                boxes = result.boxes.cpu()
                raw.append((boxes.xyxy.numpy(), boxes.cls.numpy().astype(int), boxes.conf.numpy()))
        return raw, time.time() - started

    targets = []
    n_gt = 0
    for _, ann_path in samples:
        gt = parse_gt(ann_path)
        targets.append(_detections(
            [[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2],
              a["bbox"][1] + a["bbox"][3]] for a in gt],
            [name_to_id[a["class_name"]] for a in gt]))
        n_gt += len(gt)

    def evaluate(source, min_conf: float):
        preds = []
        n_pred = 0
        for boxes, classes, confs in source:
            keep = confs >= min_conf
            preds.append(_detections(boxes[keep], classes[keep], confs[keep]))
            n_pred += int(keep.sum())
        metric = MeanAveragePrecision().update(predictions=preds, targets=targets).compute()
        matched, extra, missing = map(sum, zip(*(
            review_counts(p, t) for p, t in zip(preds, targets, strict=True))))
        return {"conf": min_conf, "detections": n_pred,
                "matched": matched, "extra": extra, "missing": missing,
                "precision": round(matched / max(n_pred, 1), 4),
                "recall": round(matched / max(n_gt, 1), 4),
                "map50": round(float(metric.map50), 4),
                "map50_95": round(float(metric.map50_95), 4)}

    raw, balanced_seconds = predict()
    recall_raw, recall_seconds = predict(augment=True)
    if args.sweep:
        print(json.dumps({
            "model": args.model.name, "split": args.split, "images": len(samples),
            "ground_truth": n_gt, "device": args.device, "iou": 0.5,
            "standard": threshold_sweep(raw, targets, model.names),
            "tta": threshold_sweep(recall_raw, targets, model.names),
        }, ensure_ascii=False))
        return

    print(json.dumps({
        "model": args.model.name, "split": args.split, "device": args.device,
        "images": len(samples), "ground_truth": n_gt,
        "classes": model.names, "full_pr": evaluate(raw, 0.001),
        "operating_point": evaluate(raw, args.operating_conf),
        "recall_profile": evaluate(recall_raw, args.recall_conf),
        "seconds": {"balanced": round(balanced_seconds, 2),
                    "recall": round(recall_seconds, 2)},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
