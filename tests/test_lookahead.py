from PIL import Image


def test_one_slot_is_scoped_to_file_project_and_engine(tmp_path, make_image, monkeypatch):
    from server import lookahead, examples

    path = make_image(tmp_path, "example.jpg")
    monkeypatch.setattr(examples, "spots", lambda _: ["components"])
    assert lookahead.prepare(2, 3, path, "shape")
    assert lookahead.take(1, 3, path, "shape") is None
    assert lookahead.take(2, 4, path, "shape") is None
    assert lookahead.take(2, 3, path, "shape") == ["components"]
    assert lookahead.take(2, 3, path, "shape") is None
    assert lookahead.prepare(2, 3, path, "shape")
    assert lookahead.prepare(2, 4, path, "shape")
    assert lookahead.take(2, 3, path, "shape") is None
    Image.new("RGB", (55, 55)).save(path)
    assert lookahead.take(2, 4, path, "shape") is None


def test_busy_or_cold_model_skips_background_work(monkeypatch):
    from server import dinov3

    monkeypatch.setattr(dinov3, "features", lambda *_: 1 / 0)
    with dinov3._lock:
        assert dinov3.try_prepare(None, 1) is None
    dinov3._model.cache_clear()
    assert dinov3.try_prepare(None, 1) is None
