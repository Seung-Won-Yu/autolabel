"""사진 단위 기록과 사진 간 예시 전이의 안전 경계."""
import pytest


@pytest.fixture()
def photos(client, tmp_path, make_image):
    def create():
        pid = client.post("/api/projects", json={
            "name": "review", "ontology": [{"name": "사람"}, {"name": "가방"}]}).json()["id"]
        data = make_image(tmp_path, "review.jpg", (320, 240)).read_bytes()
        images = client.post(f"/api/projects/{pid}/images", files=[
            ("files", (f"{i}.jpg", data, "image/jpeg")) for i in range(3)]).json()["saved"]
        return pid, *images
    return create


def approve(client, iid):
    initial = [{"key": "original", "class_name": "가방", "source": "model",
                "bbox": [2, 4, 50, 60], "engine": "student", "profile": "balanced"}]
    progress = {"initial": initial, "active_ms": 1220, "wait_ms": 341}
    annotation = {"source": "human", "review_key": "original", "class_name": "사람",
                  "bbox": [10, 20, 50, 60]}
    r = client.put(f"/api/images/{iid}/annotations", json={
        "annotations": [annotation], "review": progress})
    assert r.status_code == 200
    return client.put(f"/api/images/{iid}/status", json={
        "status": "approved", "review": progress}).json()["exemplar"]


def test_lookahead_uses_current_examples_not_old_candidates(client, photos, monkeypatch):
    from server import examples

    pid, a, b, c = photos()
    approve(client, a)
    prepare = f"/api/projects/{pid}/images/{c}/prepare?engine=shape"
    assert client.post(prepare.replace(f"/{pid}/", "/999999/")).status_code == 404
    assert client.post(prepare.replace(f"images/{c}", f"images/{a}")).json() == {"ready": False}
    assert client.post(prepare).json() == {"ready": True}
    approve(client, b)
    client.put(f"/api/images/{a}/status", json={"status": "unlabeled"})
    seen = []

    def search(target, sources, mode, *, prepared):
        seen.extend(ex["image_id"] for _, boxes in sources for ex in boxes)
        assert prepared() == []
        return [], [], 0

    monkeypatch.setattr(examples, "search", search)
    response = client.get(f"/api/images/{c}/transfer?mode=shape&prefetch=true").json()
    assert response["prefetch_hit"] == "shape"
    assert seen == [b]
    assert client.get(f"/api/images/{c}/annotations").json() == []


def test_manual_review_replaces_stats_and_reverts(client, photos):
    pid, a, b, c = photos()
    summary = f"/api/projects/{pid}/review-summary"
    for _ in range(2):
        ref = approve(client, a)
        assert ref["bbox"] == [10, 20, 50, 60] and ref["class_name"] == "사람"
    assert client.get(summary).json() == {
        "reviewed": 1, "approved": 1, "active_ms": 1220, "wait_ms": 341,
        "added": 0, "removed": 0, "relabeled": 1, "resized": 1, "accepted": 0}
    client.put(f"/api/images/{a}/status", json={"status": "unlabeled"})
    assert client.get(summary).json()["reviewed"] == 0
    assert client.get(f"/api/images/{a}/review").json()["initial"][0]["engine"] == "student"
    client.post("/api/images/bulk-status", json={"image_ids": [a, b], "status": "approved"})
    assert client.get(summary).json()["reviewed"] == 0
    assert client.get(f"/api/images/{c}/transfer?reference_id={a}").status_code == 409
    client.put(f"/api/images/{c}/status", json={"status": "rejected", "review": {
        "initial": [], "active_ms": 580, "wait_ms": 0}})
    assert client.get(summary).json()["reviewed"] == 1
    assert client.get(summary).json()["approved"] == 0
    assert client.delete(f"/api/projects/{pid}").status_code == 200
    assert client.get(f"/api/images/{a}/review").json() is None


def test_bad_review_rolls_back_annotations_and_status(client, photos):
    pid, a, _, _ = photos()
    progress = {"initial": [], "active_ms": -1, "wait_ms": 0}
    path = f"/api/images/{a}"
    assert client.put(path + "/annotations", json={"review": progress, "annotations": [
        {"class_name": "사람", "bbox": [1, 2, 3, 4]}]}).status_code == 400
    assert client.get(path + "/annotations").json() == []
    assert client.put(path + "/status", json={"status": "approved", "review": progress}).status_code == 400
    assert client.get(f"/api/projects/{pid}/images").json()[0]["status"] == "unlabeled"


def test_transfer_only_suggests_new_boxes_within_project(client, photos, monkeypatch):
    from server import ml
    from server.db import get_db

    pid, a, b, c = photos()
    _, other, _, _ = photos()
    example = approve(client, a)
    calls = []

    def detect(reference, target, ref):
        calls.append(ref)
        return [{"class_name": "사람", "bbox": [x, 10, 40, 45], "confidence": .45,
                 "meta": {"engine": "yoloe", "reference_id": a}}
                for x in [20, 21, 160]]

    monkeypatch.setattr(ml, "transfer_boxes", detect)
    url = lambda iid: f"/api/images/{iid}/transfer?reference_id={a}"
    assert client.get(url(other)).status_code == 409
    assert client.get(url(a)).status_code == 409
    with get_db() as conn:
        conn.execute("UPDATE images SET split='test' WHERE id=?", (c,))
    assert client.get(url(c)).status_code == 409
    assert not calls
    client.put(f"/api/images/{b}/annotations", json={"annotations": [
        {"class_name": "사람", "bbox": [19, 10, 41, 45]}]})
    found = client.get(url(b)).json()["detections"]
    assert calls == [example] and len(found) == 1 and found[0]["bbox"][0] == 160
    assert len(client.get(f"/api/images/{b}/annotations").json()) == 1
    assert client.get(f"/api/projects/{pid}/review-summary").json()["reviewed"] == 1
    with get_db() as conn:
        conn.execute("UPDATE images SET is_val=1 WHERE id=?", (a,))
    assert client.get(url(b)).status_code == 409
    assert calls == [example]


@pytest.mark.parametrize("engine", ["yoloe", "shape", "dinov3", "sam3_example"])
def test_accepted_suggestion_is_not_auto_approved_or_used_as_a_new_seed(client, photos, engine):
    pid, a, b, _ = photos()
    approve(client, a)
    box = [5, 10, 90, 100]
    progress = {"initial": [], "active_ms": 210, "wait_ms": 230, "exemplar_key": "proposal"}
    path = f"/api/images/{b}"
    client.put(path + "/status", json={"status": "prelabeled"})
    ann = {"review_key": "proposal", "class_name": "사람", "source": "human", "bbox": box,
           "confidence": .99, "meta": {"engine": engine, "reference_id": a,
                                       "proposed_bbox": box, "proposed_class": "사람"}}
    def save(item):
        response = client.put(path + "/annotations", json={"annotations": [item], "review": progress})
        assert response.status_code == 200
        return response.json()["annotations"][0]
    saved = save(ann)
    result = client.post(f"/api/projects/{pid}/auto-approve", json={}).json()
    assert result["approved"] == 0 and result["skipped_unsafe_model"] == 1
    decision = {"status": "approved", "review": progress}
    assert client.put(path + "/status", json=decision).json()["exemplar"] is None
    stats = client.get(path + "/review").json()
    assert stats["added"] == 1 and stats["accepted"] == 1
    save({**saved, "bbox": [15, 10, 90, 100]})
    assert client.put(path + "/status", json=decision).json()["exemplar"]["bbox"][0] == 15


def test_cumulative_search_and_comparison_are_project_local(client, photos, monkeypatch):
    from io import BytesIO
    from PIL import Image
    from server import ml, train
    from server.db import get_db

    monkeypatch.setattr(ml, "transfer_boxes", lambda *_: pytest.fail("unexpected model call"))
    pid, *_ = photos()
    other, foreign, *_ = photos()
    approve(client, foreign)
    url = f"/api/projects/{pid}"
    assert client.put(url + "/auto-train", json={"enabled": False}).json() == {"enabled": False}
    assert client.get(f"/api/projects/{other}").json()["auto_train"]
    assert train.maybe_start_training(pid, debounce=True)["status"] == "disabled"
    assert train.maybe_start_training(pid)["status"] == "disabled"

    img = Image.new("L", (320, 240), 255)
    img.paste(0, (25, 25, 31, 31))
    img.paste(0, (145, 145, 162, 162))
    stream = BytesIO()
    img.save(stream, format="PNG")
    a, b, c = client.post(url + "/images", files=[
        ("files", (f"s{i}.png", stream.getvalue(), "image/png")) for i in range(3)]).json()["saved"]
    progress = dict(initial=[], active_ms=700, wait_ms=30, search_mode="shape")
    for iid, cls, box in [(a, "사람", [20, 20, 16, 16]), (b, "가방", [140, 140, 27, 27])]:
        item = dict(source="human", review_key="corrected", class_name=cls, bbox=box)
        client.put(f"/api/images/{iid}/annotations", json={"annotations": [item], "review": progress})
        client.put(f"/api/images/{iid}/status", json={"status": "approved", "review": progress})
    search = f"/api/images/{c}/transfer?mode=shape"
    result = client.get(search).json()
    assert {e["image_id"] for e in result["examples"]} == {a, b}
    assert {e["class_name"] for e in result["detections"]} == {"사람", "가방"}
    assert client.get(f"/api/images/{c}/annotations").json() == []
    assert client.get(url + "/review-comparison").json() == [
        dict(search_mode="shape", photos=2, active_ms=1400, wait_ms=60, edits=2,
             manual_boxes=2, accepted=0)]
    with get_db() as conn:
        conn.execute("UPDATE images SET split='val' WHERE id=?", (b,))
    assert [d["class_name"] for d in client.get(search).json()["detections"]] == ["사람"]
    client.put(f"/api/images/{a}/status", json={"status": "unlabeled"})
    assert client.get(search).json()["images"] == 0
    assert client.get(url + "/review-comparison").json()[0]["photos"] == 1


def test_auto_search_spreads_prompts_across_photos(tmp_path, make_image, monkeypatch):
    from PIL import Image
    from server import examples, ml

    seen = []
    monkeypatch.setattr(ml, "transfer_available", lambda: True)
    monkeypatch.setattr(ml, "transfer_boxes", lambda _src, _dst, ex: seen.append(ex["image_id"]) or [])
    sources = [(make_image(tmp_path, f"{i}.png", (80, 80)),
                [{"image_id": i, "bbox": [10, 10, 20, 20]}] * 4) for i in range(4)]
    _, used, missing = examples.search(Image.new("RGB", (80, 80)), sources, "auto")
    assert seen == [0, 1, 2] and len(used) == 3 and missing == 0


def test_dinov3_explicit_mode_never_falls_back(client, photos, monkeypatch):
    from server import dinov3, ml

    _, a, b, c = photos()
    approve(client, a)
    approve(client, b)
    url = f"/api/images/{c}/transfer?mode=dinov3"
    monkeypatch.setattr(ml, "NO_MODELS", True)
    assert not client.get("/api/capabilities").json()["dinov3_transfer"]
    assert client.get(url).status_code == 503
    assert client.get(url + f"&reference_id={a}").status_code == 400
    monkeypatch.setattr(ml, "transfer_boxes", lambda *_: pytest.fail("unexpected YOLOE call"))

    def search(target, sources):
        assert target.size == (320, 240)
        with ml.model_load("dinov3"):
            assert sources
        used = [dict(g[0], engine="dinov3") for _, g in sources]
        return [], used, 0

    monkeypatch.setattr(dinov3, "search", search)
    result = client.get(url).json()
    assert result["model_load_ms"]["dinov3"] >= 0
    assert client.get(f"/api/images/{c}/transfer?mode=shape").json()["model_load_ms"] == {}
    assert {e["image_id"] for e in result["examples"]} == {a, b}
    assert result["detections"] == []
    assert not client.get(f"/api/images/{c}/annotations").json()


def test_dinov3_localizes_features_without_copying_source_coordinates():
    import numpy as np
    from server import dinov3

    ref = np.zeros((12, 20, 2), dtype=np.float32)
    ref[..., 0] = 1
    target = ref.copy()
    box = {"class_name": "unknown", "bbox": [20, 20, 50, 60], "image_id": 7}
    assert dinov3._prototype(ref, (200, 120), box) is None
    ref[2:8, 2:7] = [0, 1]
    proto = dinov3._prototype(ref, (200, 120), box)
    assert dinov3.match(target, (400, 240), [proto]) == []
    target[4:10, 10:15] = [0, 1]
    found, = dinov3.match(target, (400, 240), [proto])
    assert found["bbox"] == pytest.approx([200, 80, 100, 120], abs=12)
    assert found["meta"]["engine"] == "dinov3"
    assert found["meta"]["reference_id"] == 7
    assert found["confidence"] is None


def test_contrast_keeps_other_classes_and_ambiguous_boxes(monkeypatch):
    import numpy as np
    from server import dinov3

    def proto(name, vector):
        return (np.array(vector), np.array(vector), (2, 2), {"class_name": name})
    bad = proto("A", [1., 0.])
    good = proto("A", [0., 1.])
    proposals = [{"class_name": "A"}, {"class_name": "B"}]
    monkeypatch.setattr(dinov3, "_prototype", lambda grid, size, row: (*bad[:3], row))
    assert dinov3.contrast_filter(proposals, None, None, [good], [bad]) == proposals[1:]
    assert dinov3.contrast_filter(proposals, None, None, [good, bad], [bad]) == proposals
    assert dinov3.contrast_filter(proposals, None, None, [], [bad]) == proposals
    assert dinov3.contrast_filter(proposals, None, None, [good], []) == proposals


def test_contrast_supplements_only_empty_results(client, photos, monkeypatch):
    from server import adaptive, dinov3
    _, a, b, _ = photos()
    approve(client, a)
    url = f"/api/images/{b}/transfer?mode=contrast"
    boxes = [dict(class_name="사람", bbox=[10 + i*30, 10, 12, 10], confidence=None)
             for i in range(7)]
    primary = boxes[:1]
    calls = []

    def search(*args, **kwargs):
        return primary, [], 0, dict(route=["base"], failed=[])

    def supplement(*args, evidence, report, **kwargs):
        calls.append(evidence)
        report.update(positives=1, negatives=0, suppressed=0)
        return boxes, [], 0

    monkeypatch.setattr(adaptive, "search", search)
    monkeypatch.setattr(dinov3, "search", supplement)
    assert client.get(url).json()["detections"] == primary
    assert not calls
    primary.clear()
    assert client.get(url.replace("contrast", "feedback")).json()["detections"] == []
    assert not calls
    result = client.get(url).json()
    assert result["detections"] == boxes[:5]
    assert result["routing"]["contrast"]["positives"] == 1
    assert len(calls) == 1
    assert client.get(f"/api/images/{b}/annotations").json() == []


def test_explicit_negatives_require_current_approval_and_never_become_labels(client, photos):
    from server import review
    from server.db import get_db
    pid, a, b, _ = photos()
    other, *_ = photos()
    path = f"/api/images/{a}"
    negative = dict(class_name="사람", bbox=[5, 10, 30, 20])
    progress = dict(initial=[], active_ms=1, wait_ms=0, search_mode="contrast", negatives=[negative])

    def memory(project=pid):
        with get_db() as conn:
            return review.contrast_examples(conn, project, {"사람": "person"})[1]

    assert client.put(path+"/annotations", json=dict(annotations=[], review=progress)).is_success
    assert not memory()
    assert client.get(path+"/review").json()["negatives"] == [negative]
    assert client.put(path+"/status", json=dict(status="approved", review=progress)).is_success
    assert memory()[0][1] == [negative]
    assert not memory(other)
    assert client.get(path+"/annotations").json() == []
    with get_db() as conn:
        assert not review.project_examples(conn, pid, 6, 24)
        conn.execute("UPDATE images SET split='test' WHERE id=?", (a,))
    assert not memory()
    with get_db() as conn:
        conn.execute("UPDATE images SET split='train' WHERE id=?", (a,))
    client.put(path+"/status", json=dict(status="unlabeled"))
    assert not memory()
    item = dict(**negative, source="human", review_key="correction")
    client.put(path+"/annotations", json=dict(annotations=[item], review=progress))
    client.put(path+"/status", json=dict(status="approved", review=progress))
    assert not memory()
    assert client.get(path+"/review").json()["negatives"] == []
    progress["negatives"] = [dict(class_name="사람", bbox=[0, 1, -3, 2])]
    assert client.put(f"/api/images/{b}/status", json=dict(status="approved", review=progress)).status_code == 400


def test_feedback_only_uses_current_manual_approvals(client, photos):
    from server import feedback
    from server.db import get_db

    pid, a, b, c = photos()
    other, *_ = photos()
    approve(client, a)
    path = f"/api/images/{b}"
    url = f"/api/images/{c}/transfer?mode=feedback"
    routing = client.get(url).json()["routing"]
    exposure = dict(route=["base"], context=routing["context"], shown=3, ms=550)
    progress = dict(initial=[], active_ms=5, wait_ms=550, search_mode="feedback", exposure=exposure)
    anns = [dict(review_key=f"k{i}", class_name="사람", source="human", bbox=[x, 20, 30, 30],
                 meta=dict(engine="yoloe", proposed_bbox=[i*50, 20, 30, 30], proposed_class="사람"))
            for i, x in enumerate([0, 56])]
    assert client.put(path+"/annotations", json=dict(annotations=anns, review=progress)).is_success
    assert client.get(url).json()["routing"]["policy"]["stats"] == []
    for _ in range(2):
        assert client.put(path+"/status", json=dict(status="approved", review=progress)).is_success
    policy = client.get(url+"&recheck=true").json()["routing"]["policy"]
    assert policy["reason"] == "requested"
    assert policy["stats"] == [dict(route=["base"], kept=1, corrected=1, manual=0,
                                    photos=1, shown=3, ms=550)]
    with get_db() as conn:
        assert not feedback.history(conn, other, {"사람":"사람", "가방":"가방"})
        assert not feedback.history(conn, pid, {"사람":"new prompt"})
        conn.execute("UPDATE images SET split='test' WHERE id=?", (b,))
    assert not client.get(url).json()["routing"]["policy"]["stats"]
    with get_db() as conn:
        conn.execute("UPDATE images SET split='train' WHERE id=?", (b,))
    client.put(path+"/status", json={"status":"unlabeled"})
    assert not client.get(url).json()["routing"]["policy"]["stats"]


def test_adaptive_choice_rewards_unique_hits_not_duplicates(client):
    from server.adaptive import choose, combine
    a, b, c = [dict(class_name="object", bbox=[x, 2, 40, 30]) for x in (1, 80, 160)]
    output = {"base": [a], "dino": [a, c], "refine": [a, b], "text": [a, c]}
    assert choose([])[0] == ("base",)
    assert choose([(output, [a, b])])[0] == ("refine",)
    output["refine"] = [b]
    route, evidence = choose([(output, [a, b])])
    assert route == ("base", "refine")
    assert evidence["dino"] == dict(hits=1, extra=1)
    assert combine({"base": [a], "text": [a, b]}, ("base", "text")) == [a, b]


def test_adaptive_replays_only_older_examples_and_respects_undo(client, photos, monkeypatch, make_image, tmp_path):
    from server import adaptive
    pid, a, b, c = photos()
    approve(client, a)
    approve(client, b)
    calls = []
    data = make_image(tmp_path, "target.jpg").read_bytes()
    target = client.post(f"/api/projects/{pid}/images", files=[
        ("files", ("target.jpg", data, "image/jpeg"))]).json()["saved"][0]
    url = f"/api/images/{target}/transfer?mode=adaptive"

    def predict(image, sources, prompts, engines, initial=None):
        ids = [g[0]["image_id"] for _, g in sources]
        calls.append((ids, engines))
        out = {e: [] for e in engines}
        if "dino" in engines:
            out["dino"] = [dict(class_name="사람", bbox=[10,20,50,60], confidence=None)]
        return out, [], 0, []
    monkeypatch.setattr(adaptive, "_predict", predict)
    monkeypatch.setattr(adaptive.dinov3, "available", lambda: True)
    assert client.get(url).json()["routing"]["trials"] == 0
    calls.clear()
    approve(client, c)
    assert client.get(url + f"&reference_id={a}").status_code == 400
    result = client.get(url).json()
    assert result["routing"]["route"] == ["dino"]
    assert result["routing"]["trials"] == 1
    assert all(ids == [b, a] for ids, _ in calls[:-1])
    assert calls[-1] == ([c, b, a], ("dino",))
    assert client.get(f"/api/images/{target}/annotations").json() == []
    calls.clear()
    assert client.get(url).json() == result
    assert len(calls) == 1
    client.put(f"/api/images/{b}/status", json={"status": "unlabeled"})
    assert client.get(url).json()["routing"]["trials"] == 0
    assert calls[-1] == ([c, a], ("base",))
    _, _, _, other = photos()
    assert client.get(f"/api/images/{other}/transfer?mode=adaptive").json()["images"] == 0


def test_adaptive_accepts_for_scoring_but_not_as_references(client, photos, monkeypatch):
    from server import adaptive
    _, a, b, c = photos()
    approve(client, a)
    path = f"/api/images/{b}"
    box = [70, 10, 50, 50]
    progress = {"initial": [], "active_ms": 100, "wait_ms": 200, "search_mode": "adaptive"}
    anns = [
        dict(review_key="draw", class_name="사람", source="human", bbox=[10,20,50,60]),
        dict(review_key="click", class_name="사람", source="human", bbox=box,
             meta=dict(engine="sam3_example", proposed_class="사람", proposed_bbox=box, reference_id=a)),
    ]
    assert client.put(path+"/annotations", json=dict(annotations=anns, review=progress)).is_success
    assert client.put(path+"/status", json=dict(status="approved", review=progress)).is_success
    def search(image, history, prompts, pid, accepted):
        assert accepted[b] == [dict(class_name="사람", bbox=box)]
        assert [r["key"] for r in history[0][1]] == ["draw"]
        return [], [], 0, {}
    monkeypatch.setattr(adaptive, "search", search)
    assert client.get(f"/api/images/{c}/transfer?mode=adaptive").is_success


def test_adaptive_failed_model_reverts_to_base(client, monkeypatch):
    from server import adaptive
    monkeypatch.setattr(adaptive, "choose", lambda _: (("dino",), {}))
    def predict(image, sources, prompts, engines, initial=None):
        if engines == ("dino",):
            return {}, [], 0, ["DINOv3"]
        return {"base": [dict(bbox=[1,1,3,3])]}, [], 0, []
    monkeypatch.setattr(adaptive, "_predict", predict)
    rows, _, _, note = adaptive.search(None, [], {}, 9, {})
    assert len(rows) == 1
    assert note["route"] == ("base",) and note["failed"] == ["DINOv3"]
