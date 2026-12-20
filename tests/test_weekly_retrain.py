from scripts import weekly_retrain as wr


def test_summaries_cover_promotion_rejection_and_failure():
    promoted = {"results": {"6": {"old_ic": 0.0876, "new_ic": 0.1144, "delta": 0.0269, "promoted": True}}}
    assert "6h 모델 교체" in wr.summarize(promoted) and "0.1144" in wr.summarize(promoted)
    kept = {"results": {"6": {"old_ic": 0.09, "new_ic": 0.08, "delta": -0.01, "promoted": False}}}
    assert "교체 안 함" in wr.summarize(kept)
    failed = {"results": {"6": {"promoted": False}}, "release_error": "Staged calibration has no samples: long_12h"}
    assert "반영 실패" in wr.summarize(failed)


def test_procedure_is_the_registered_command():
    assert wr.PROCEDURE == ["--horizons", "6", "--min-delta", "0"]
