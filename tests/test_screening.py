import pytest
from pydantic import ValidationError
from paper_scout import database as db, llm_screening as llm
from paper_scout.decisions import effective_decision
from paper_scout.models import AbstractScreenResult


def test_reject_empty_and_fabricated_results(seeded, result, monkeypatch):
    with pytest.raises(ValidationError):
        AbstractScreenResult.model_validate({})
    cfg, rows = seeded
    result["evidence"][0]["quote"] = "not present anywhere"
    monkeypatch.setattr(llm, "_call", lambda *args: result)
    stats = llm.batch_abstract_screen(rows[:1], cfg)
    assert stats["failed"] == 1
    saved = db.list_screening_records(cfg["id"])[0]
    assert saved["screening_status"] == "failed"
    assert saved["abstract_screen_decision"] == ""
    assert effective_decision(saved) == "failed"


def test_cache_covers_full_input_and_runtime(seeded, monkeypatch):
    cfg, rows = seeded
    base = rows[0]
    fp = llm.screening_fingerprint(base, cfg)
    assert llm.screening_fingerprint({**base, "abstract": base["abstract"] + "new tail"}, cfg) != fp
    assert llm.screening_fingerprint({**base, "title": "new title"}, cfg) != fp
    assert llm.screening_fingerprint(base, {**cfg, "screening_prompt": "new instruction"}) != fp
    monkeypatch.setattr(llm, "LLM_MODEL", "different-model")
    assert llm.screening_fingerprint(base, cfg) != fp


def test_resume_limit_counts_only_new_calls(seeded, result, monkeypatch):
    cfg, rows = seeded
    calls = []
    def call(*args):
        calls.append(args)
        return result
    monkeypatch.setattr(llm, "_call", call)
    first = llm.batch_abstract_screen(rows, cfg, max_new_calls=1)
    assert (first["success"], first["deferred"]) == (1, 2)
    second = llm.batch_abstract_screen(rows, cfg, max_new_calls=1)
    assert (second["cached"], second["success"], second["deferred"]) == (1, 1, 1)
    third = llm.batch_abstract_screen(rows, cfg, max_new_calls=1)
    assert (third["cached"], third["success"], third["deferred"]) == (2, 1, 0)
    assert len(calls) == 3
    assert llm.batch_abstract_screen(rows, cfg, max_new_calls=0)["cached"] == 3


def test_abstract_update_invalidates_even_after_first_200_chars(seeded, result, monkeypatch):
    cfg, rows = seeded
    monkeypatch.setattr(llm, "_call", lambda *args: result)
    llm.batch_abstract_screen(rows[:1], cfg)
    paper_id = rows[0]["paper_id"]
    db.update_paper_metadata(paper_id, {"abstract": rows[0]["abstract"] + " changed"})
    changed = next(r for r in db.list_screening_records(cfg["id"]) if r["paper_id"] == paper_id)
    assert effective_decision(changed) == "pending"
    assert llm.batch_abstract_screen([changed], cfg)["success"] == 1


def test_failed_call_is_retryable(seeded, result, monkeypatch):
    cfg, rows = seeded
    def fail(*args):
        raise TimeoutError("test timeout")
    monkeypatch.setattr(llm, "_call", fail)
    assert llm.batch_abstract_screen(rows[:1], cfg)["failed"] == 1
    monkeypatch.setattr(llm, "_call", lambda *args: result)
    assert llm.batch_abstract_screen(rows[:1], cfg)["success"] == 1


def test_missing_abstract_never_calls_llm(seeded, monkeypatch):
    cfg, rows = seeded
    def fail(*args):
        pytest.fail("LLM must not run")
    monkeypatch.setattr(llm, "_call", fail)
    stats = llm.batch_abstract_screen([{**rows[0], "abstract": ""}], cfg)
    assert stats["skipped_missing_abstract"] == 1
    assert stats["attempted"] == 0


def test_force_still_obeys_limit(seeded, result, monkeypatch):
    cfg, rows = seeded
    monkeypatch.setattr(llm, "_call", lambda *args: result)
    llm.batch_abstract_screen(rows, cfg)
    stats = llm.batch_abstract_screen(rows, cfg, force=True, max_new_calls=1)
    assert stats["attempted"] == 1 and stats["deferred"] == 2


def test_model_change_with_zero_budget_marks_stale_results_pending(seeded, result, monkeypatch):
    cfg, rows = seeded
    monkeypatch.setattr(llm, "_call", lambda *args: result)
    llm.batch_abstract_screen(rows[:1], cfg)
    monkeypatch.setattr(llm, "LLM_MODEL", "new-model")
    stats = llm.batch_abstract_screen(rows[:1], cfg, max_new_calls=0)
    assert stats["deferred"] == 1
    row = next(r for r in db.list_screening_records(cfg["id"]) if r["id"] == rows[0]["id"])
    assert effective_decision(row) == "pending"
