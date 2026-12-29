"""박스 겹침 계산. 박스는 [x, y, 폭, 높이].

ensemble.iou와는 분모 처리가 달라 정확히 경계값(예: 0.5)인 박스의 판정이 갈릴 수
있다. 이미 잰 실험 수치가 바뀌지 않도록 합치지 않았다.
"""


def _intersection(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return (max(0, min(ax + aw, bx + bw) - max(ax, bx))
            * max(0, min(ay + ah, by + bh) - max(ay, by)))


def iou(a, b) -> float:
    inter = _intersection(a, b)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-6)


def overlap(a, b) -> float:
    """겹침 정도 — IoU와 양방향 포함률 중 최대.

    IoU만 보면 큰 라벨 안에 작은 예측이 통째로 들어가도 값이 낮게 나온다
    (예: 라벨 면적의 1/4을 차지하며 완전히 포함 → IoU 0.25). 그건 새 객체가
    아니라 같은 객체를 좁게 잡은 것이다.
    """
    inter = _intersection(a, b)
    if inter <= 0:
        return 0.0
    return max(iou(a, b), inter / (a[2] * a[3] + 1e-6), inter / (b[2] * b[3] + 1e-6))
