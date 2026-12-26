"""검수 후보 집계가 중복·오분류·누락을 숨기지 않는지 확인한다."""
from scripts.eval_release_pcb import _detections, review_counts, threshold_sweep


def test_review_counts_duplicate_and_wrong_class():
    boxes = [[0, 0, 10, 10], [20, 0, 30, 10]]
    target = _detections(boxes, [0, 1])
    pred = _detections([boxes[0], *boxes], [0, 0, 0], [.9, .8, .7])
    assert review_counts(pred, target) == (1, 2, 1)


def test_review_counts_highest_confidence_first_and_iou_boundary():
    # 두 정답 중 왼쪽에 더 가까운 높은 점수의 박스가 먼저 매칭된다.
    target = _detections([[0, 0, 10, 10], [3, 0, 13, 10]], [0, 0])
    pred = _detections([[0, 0, 5, 10], [1, 0, 11, 10]], [0, 0], [.6, .9])
    assert review_counts(pred, target) == (1, 1, 1)
    pred = _detections([[0, 0, 5, 10]], [0], [.9])
    assert review_counts(pred, target) == (1, 0, 1)


def test_review_counts_empty():
    empty = _detections([], [], [])
    one = _detections([[0, 0, 10, 10]], [0], [.5])
    assert review_counts(empty, one) == (0, 0, 1)
    assert review_counts(one, empty) == (0, 1, 0)
    assert review_counts(empty, empty) == (0, 0, 0)


def test_sweep_preserves_class_counts_and_includes_threshold_boundary():
    target = _detections([[0, 0, 5, 5]], [0])
    pred = _detections([[0, 0, 5, 5], [0, 0, 5, 5]], [0, 1], [.3, .1])
    rows = threshold_sweep([(pred.xyxy, pred.class_id, pred.confidence)],
                           [target], {0: "open", 1: "short"})
    assert rows[1]["classes"]["short"] == {"detections": 1, "matched": 0, "ground_truth": 0}
    assert rows[5]["conf"] == .30
    assert rows[5]["classes"]["open"]["matched"] == 1
    assert rows[5]["classes"]["short"]["detections"] == 0
    assert rows[6]["classes"]["open"]["matched"] == 0
