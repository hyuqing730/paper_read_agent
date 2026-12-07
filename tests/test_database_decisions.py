import sqlite3
from pathlib import Path
import pytest
from paper_scout import database as db
from paper_scout.decisions import effective_decision, decision_groups
from paper_scout.exporters import build_export_tables, csv_bytes
from paper_scout.models import PaperRecord
from paper_scout.prefilter import high_recall_prefilter


@pytest.mark.parametrize("manual,expected", [("最终纳入", "included"), ("最终排除", "excluded"), ("人工待定", "pending")])
def test_manual_overrides_model(seeded, manual, expected):
    cfg, rows = seeded
    db.set_manual_review(rows[0]["id"], manual, "review")
    records = db.list_screening_records(cfg["id"])
    row = next(r for r in records if r["id"] == rows[0]["id"])
    assert effective_decision({**row, "abstract_screen_decision": "纳入候选", "screening_status": "success"}) == expected
    tables = build_export_tables(cfg["id"])
    included = {r["id"] for r in tables["03_final_title_abstract_candidates.csv"]}
    assert (row["id"] in included) == (manual == "最终纳入")
    assert sum(map(len, decision_groups(records).values())) == len(records)


def test_missing_abstract_remains_visible(research):
    rows = high_recall_prefilter([dict(id=1, title="Unknown", abstract="", year=2025)],
                                {**research, "include_no_abstract": False})
    assert len(rows) == 1
    assert rows[0]["prefilter_decision"] == "PREFILTER_MISSING_ABSTRACT"


def test_duplicate_papers_in_one_batch():
    paper = PaperRecord(conference="ICLR", year=2025, track="main", acceptance_type="poster", title="Duplicate")
    result = db.upsert_papers([paper, paper])
    assert result["inserted"] == 1 and result["updated"] == 1
    assert len(db.load_papers()) == 1


def test_empty_csv_has_headers():
    assert "screening_status" in csv_bytes([]).decode("utf-8-sig")


def test_v3_migration_preserves_data_and_runs_once(tmp_path, monkeypatch):
    legacy = tmp_path / "legacy.db"
    with sqlite3.connect(legacy) as conn:
        conn.executescript((Path(__file__).parent / "fixtures/schema_v3.sql").read_text())
        conn.execute("INSERT INTO app_meta VALUES('schema_version','3')")
        conn.execute("INSERT INTO projects(project_name,created_at,updated_at) VALUES('legacy','old','old')")
    monkeypatch.setattr(db, "DB_PATH", legacy)
    db.init_db()
    assert db.list_projects()[0]["project_name"] == "legacy"
    with db.connect() as conn:
        assert conn.execute("SELECT value FROM app_meta WHERE key='schema_version'").fetchone()[0] == "4"
        conn.execute("INSERT INTO source_runs(conference,year,status,started_at,finished_at) VALUES('ICLR',2026,'not_published','now','now')")
    db.init_db()
    assert db.list_source_runs()[0]["status"] == "not_published"


def test_retrieval_mode_is_persisted_and_versioned(research):
    _, first, _, _ = db.save_project_version(research)
    _, second, version, _ = db.save_project_version({**research, "retrieval": "hybrid"})
    assert second != first and version == 2
    assert db.get_config_version(first)["retrieval"] == "lexical"
    assert db.get_config_version(second)["retrieval"] == "hybrid"
