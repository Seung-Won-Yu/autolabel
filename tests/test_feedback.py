from server.feedback import context, decide


def review(route="base", **overrides):
    return dict(dict(route=[route], shown=3, kept=0, corrected=0, manual=2, ms=350,
                     decision="compare", classes=["scratch"]), **overrides)


def choose(rows, force=False):
    return decide(rows, {"scratch": "scratch"}, {"shape", "base", "dino"}, force)


def test_reuse_needs_evidence_and_favors_unchanged_acceptance():
    good = review("dino", kept=2, manual=0)
    corrected = review("base", corrected=2, manual=0)
    assert choose([good] * 2)["decision"] == "compare"
    result = choose([corrected] * 3 + [good] * 3)
    assert result["selected"] == ["dino"]
    assert result["stats"][0]["corrected"] == 6
    assert choose([corrected] * 3)["decision"] == "compare"
    assert choose([review("text", kept=3)] * 4)["decision"] == "compare"


def test_pause_is_temporary_and_not_used_for_cheap_searches():
    misses = [review()] * 3
    assert choose(misses)["decision"] == "rest"
    assert choose([review(ms=10)] * 3)["decision"] == "compare"
    assert choose(misses, True)["reason"] == "requested"
    assert choose([review(classes=["dent"]), *misses])["reason"] == "new_class"
    rests = [review("shape", decision="rest")] * 2
    result = choose(rests + misses)
    assert result["reason"] == "periodic"
    assert len(result["stats"]) == 1
    assert choose([review(kept=1), *misses])["decision"] != "rest"


def test_context_includes_prompt_not_order():
    assert context({"a":"first", "b":"second"}) == context({"b":"second", "a":"first"})
    assert context({"a":"first"}) != context({"a":"other"})


def test_periodic_limits_replay_but_requested_compares_full_window(monkeypatch, tmp_path):
    from server import adaptive

    seen = []
    def trial(pid, sample, sources, prompts, engines, initial=None):
        if engines == ("shape",):
            seen.append(sample[0])
        return {engine: [] for engine in engines}, []

    monkeypatch.setattr(adaptive, "_trial", trial)
    monkeypatch.setattr(adaptive, "_predict", lambda *a, **kw: ({"base": []}, [], 0, []))
    history = [(tmp_path / str(i), [dict(image_id=i, class_name="scratch")]) for i in range(6)]
    for reason, n in [("periodic", 1), ("requested", 4), ("collect", 4)]:
        seen.clear()
        adaptive.search(None, history, {}, 1, {}, policy=dict(selected=None, reason=reason))
        assert seen == [p for p, _ in history[:n]]
