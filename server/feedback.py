"""Select a previously observed search route; never cache detections or train a model."""
from collections import defaultdict
from hashlib import sha256
import json
from typing import Literal

from pydantic import BaseModel, Field

Engine = Literal["base", "shape", "dino", "text", "refine"]
WINDOW = 16
MIN_PHOTOS = 3
RECHECK_AFTER = 2


class Exposure(BaseModel):
    route: list[Engine] = Field(min_length=1, max_length=2)
    shown: int = Field(ge=0, le=64, strict=True)
    ms: int = Field(ge=0, le=2**40, strict=True)
    decision: Literal["compare", "reuse", "rest"] = "compare"
    context: str = Field(pattern=r"^[0-9a-f]{64}$")


def context(prompts):
    return sha256(json.dumps(prompts, sort_keys=True).encode()).hexdigest()


def history(conn, pid, prompts, mode="feedback"):
    rows = conn.execute("""
        SELECT r.feedback, r.manual_boxes, r.final
        FROM image_reviews r JOIN images i ON i.id=r.image_id
        WHERE i.project_id=? AND i.review_source='manual' AND i.status='approved'
          AND i.is_val=0 AND (i.split IS NULL OR i.split='train')
          AND r.completed_at IS NOT NULL AND r.feedback IS NOT NULL
          AND (r.search_mode='contrast')=?
        ORDER BY r.completed_at DESC, i.id DESC LIMIT ?""", (pid, mode == "contrast", WINDOW))
    result = []
    token = context(prompts)
    for row in rows:
        entry = json.loads(row["feedback"])
        if entry["context"] != token:
            break
        classes = sorted({b["class_name"] for b in json.loads(row["final"]) if b["source"] == "human"})
        result.append({**entry, "manual": row["manual_boxes"], "classes": classes})
    return result


def decide(rows, prompts, available, force=False):
    """Compare route combinations as a unit. An unclicked suggestion is not a false positive."""
    totals = defaultdict(lambda: dict(photos=0, shown=0, kept=0, corrected=0, manual=0, ms=0))
    streak = 0
    for i, row in enumerate(rows):
        if i == streak and row["decision"] != "compare":
            streak += 1
        if row["decision"] == "rest":
            continue
        route = tuple(row["route"])
        if not set(route) <= available:
            continue
        t = totals[route]
        t["photos"] += 1
        for field in ("shown", "kept", "corrected", "manual", "ms"):
            t[field] += row[field]
    stats = [dict(route=list(route), **t) for route, t in totals.items()]

    def result(reason, route=None, decision="compare"):
        return dict(reason=reason, decision=decision, selected=route, stats=stats, context=context(prompts))

    if force:
        return result("requested")
    if streak >= RECHECK_AFTER:
        return result("periodic")
    if len(rows) > 1 and set(rows[0]["classes"]) - {c for r in rows[1:] for c in r["classes"]}:
        return result("new_class")
    eligible = [s for s in stats if s["photos"] >= MIN_PHOTOS]
    if not eligible:
        return result("collect")
    # Smoothed kept rate plus coverage. Reworked proposals carry less evidence
    # than unchanged ones. Cap the latency penalty so speed cannot swamp quality.
    def score(s):
        credit = s["kept"] + .25 * s["corrected"]
        coverage = credit / max(1, s["kept"] + s["corrected"] + s["manual"])
        return (credit / (s["shown"] + 2) + coverage
                - min(.2, s["ms"] / s["photos"] / 10000))

    best = max(eligible, key=score)
    if best["kept"] >= 2 and score(best) >= .65:
        return result("retained", best["route"], "reuse")
    if (not any(s["kept"] or s["corrected"] for s in stats)
            and best["manual"] >= 2 and best["ms"] >= 100 * best["photos"]):
        return result("low_yield", ["shape"], "rest")
    return result("uncertain")
