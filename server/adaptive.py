"""Project-local routing: replay earlier examples on later human corrections, never on the target."""
from collections import OrderedDict
from itertools import permutations
import logging
from threading import Lock

from PIL import Image

from server import dinov3, example_sam, examples, ml, review
from server.ensemble import iou

WINDOW = 4
_lock = Lock()
_cache = OrderedDict()
log = logging.getLogger(__name__)
# Measure the extra value of a second engine after suppressing duplicates.
ENGINES = ("base", "text", "dino", "refine")


def _anchors(base, dino):
    anchors = [d for d in base if d["meta"]["engine"] == "yoloe"]
    for det in dino:
        if not any(iou(det["bbox"], k["bbox"]) >= .5 for k in anchors):
            anchors.append(det)
    return anchors[:2]


def _predict(image, sources, prompts, engines, initial=None, *, prepared=None):
    output, used, missing, failures = dict(initial or {}), [], 0, []
    if "shape" in engines:
        rows, refs, missing = examples.search(image, sources, "shape", prepared=prepared and prepared.get("shape"))
        output["shape"] = examples.merge(rows, [])
        used.extend(refs)
    if "base" not in output and ("base" in engines or "refine" in engines):
        try:
            rows, refs, missing = examples.search(image, sources, "auto", prepared=prepared and prepared.get("shape"))
        except Exception:
            log.exception("YOLOE example search failed")
            failures.append("YOLOE")
            rows, refs, missing = examples.search(image, sources, "shape")
        output["base"] = examples.merge(rows, [])
        used.extend(refs)
    if ("dino" in engines or "refine" in engines) and dinov3.available():
        try:
            rows, refs, absent = dinov3.search(image, sources, prepared=prepared and prepared.get("dinov3"))
            output["dino"] = examples.merge(rows, [])
            missing = max(missing, absent)
            used.extend(refs)
        except Exception:
            log.exception("DINOv3 example search failed")
            failures.append("DINOv3")
    if ("text" in engines or "refine" in engines) and example_sam.available():
        refs = {}
        for path, group in sources:
            if path.is_file():
                for ex in group:
                    refs.setdefault(ex["class_name"], ex)
        anchors = _anchors(output.get("base", []), output.get("dino", [])) if "refine" in engines else []
        if refs:
            try:
                text, refined = example_sam.propose(image, refs, prompts, anchors, "text" in engines)
                # The text detector can return many small, loosely bounded objects.
                text = [d for d in text if d["meta"]["quality"] >= .90]
                output.update(text=examples.merge(text, []), refine=examples.merge(refined, []))
                if "text" in engines:
                    used.extend({**r, "engine": "sam3_example"} for r in refs.values())
            except Exception:
                log.exception("SAM 3 example search failed")
                failures.append("SAM 3")
    return output, used, missing, failures


def combine(outputs, route):
    # No cross-model confidence comparison: approved replay determines priority.
    kept = []
    for mode in route:
        for d in outputs.get(mode, []):
            if not any(iou(d["bbox"], other["bbox"]) >= .5 for other in kept):
                kept.append(d)
                if len(kept) == examples.MAX_RESULTS:
                    return kept
    return kept


def _score(detections, truth):
    left = list(truth)
    hit = 0
    for d in detections:
        overlap, idx = max(((iou(d["bbox"], b["bbox"]), i) for i, b in enumerate(left)
                            if b["class_name"] == d["class_name"]), default=(0, -1))
        if overlap >= .75:
            hit += 1
            left.pop(idx)
    return hit, len(detections) - hit


def choose(trials):
    """One good proposal should outweigh a few false alarms. Prefer a cheap tie."""
    best, value, evidence = ("base",), 0, {}
    active = [e for e in ("shape", *ENGINES) if any(e in outputs for outputs, _ in trials)]
    for n in (1, 2):
        for route in permutations(active, n):
            hit, extra = 0, 0
            for outputs, truth in trials:
                a, b = _score(combine(outputs, route), truth)
                hit += a
                extra += b
            if n == 1:
                evidence[route[0]] = {"hits": hit, "extra": extra}
            utility = 2*hit - extra
            if utility > value:
                best, value = route, utility
    return best, evidence


def _trial(pid, sample, sources, prompts, engines, initial=None):
    path, truth = sample

    def key(item):
        p, boxes = item
        return (p, p.stat().st_mtime_ns, tuple((b["image_id"], b["class_name"], tuple(b["bbox"]))
                                                for b in boxes))

    signature = (pid, engines, key(sample), tuple(map(key, sources)), tuple(sorted(prompts.items())),
                 ml.transfer_available(), dinov3.available(), example_sam.available())
    if signature in _cache:
        _cache.move_to_end(signature)
        return _cache[signature], []
    with Image.open(path) as raw:
        image = raw.convert("RGB")
    outputs, _, _, failed = _predict(image, sources, prompts, engines, initial)
    if not failed:
        _cache[signature] = outputs
        while len(_cache) > 64:
            _cache.popitem(last=False)
    return outputs, failed


def search(image, history, prompts, pid, accepted, *, prepared=None, policy=None):
    sources = review.limit_examples(history[:examples.MAX_IMAGES], examples.MAX_BOXES)
    if policy and policy["selected"]:
        route = tuple(policy["selected"])
        outputs, used, missing, failed = _predict(image, sources, prompts, route, prepared=prepared)
        if not failed and all(engine in outputs for engine in route):
            return combine(outputs, route), used, missing, dict(
                route=route, trials=0, evidence={}, failed=[], policy=policy)
        policy = dict(policy, decision="compare", reason="unavailable", selected=None)
    failures = set()
    trials, replay = [], []
    # Newest first. Hide the sample AND all approvals later than that sample.
    with _lock:
        window = 1 if policy and policy["reason"] in ("periodic", "new_class", "uncertain") else WINDOW
        for i in range(min(window, len(history)-1)):
            sample = history[i]
            older = review.limit_examples(history[i+1:i+1+examples.MAX_IMAGES], examples.MAX_BOXES)
            try:
                # A single repeated image is too little evidence to pay for a full comparison.
                # Require the same class in two other, distinct corrected pictures.
                classes = {b["class_name"] for b in sample[1]}
                if not any(sum(any(b["class_name"] == name for b in group) for _, group in older) >= 2
                           for name in classes):
                    continue
                outputs, failed = _trial(pid, sample, older, prompts, ("shape",))
            except OSError:
                failures.add("원본")
                continue
            truth = sample[1] + accepted.get(sample[1][0]["image_id"], [])
            trials.append((dict(outputs), truth))
            replay.append((sample, older))
            failures.update(failed)

        def compare(engines):
            for (sample, older), (outputs, _) in zip(replay, trials):
                try:
                    more, failed = _trial(pid, sample, older, prompts, engines, outputs)
                except OSError:
                    failures.add("원본")
                    continue
                outputs.update(more)
                failures.update(failed)

        _, shape = choose(trials)
        stats = shape.get("shape", {"hits": 0, "extra": 0})
        reliable = (len(trials) >= 2 and stats["hits"] >= .55 * sum(len(t) for _, t in trials)
                    and stats["extra"] <= .5 * stats["hits"])
        if not reliable:
            compare(("base",))
        _, first = choose(trials)
        stats = first.get("base", {"hits": 0, "extra": 0})
        strong = (len(trials) >= 2 and stats["hits"] >= .8 * sum(len(t) for _, t in trials)
                  and stats["extra"] <= .25 * stats["hits"])
        if not reliable and not strong and (dinov3.available() or example_sam.available()):
            compare(ENGINES[1:])
    route, evidence = choose(trials)
    options = {"prepared": prepared} if prepared else {}
    outputs, used, missing, failed = _predict(image, sources, prompts, route, **options)
    failures.update(failed)
    if failed and "base" not in route:
        if "base" not in outputs:
            base, refs, absent, errors = _predict(image, sources, prompts, ("base",))
            outputs.update(base)
            used.extend(refs)
            missing = max(missing, absent)
            failures.update(errors)
        route = tuple(r for r in route if r in outputs) + ("base",)
    meta = dict(route=route, trials=len(trials), evidence=evidence, failed=sorted(failures))
    if policy:
        meta["policy"] = policy
    return combine(outputs, route), used, missing, meta
