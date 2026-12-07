import json
from pathlib import Path
import pytest
from paper_scout import database as db, llm_screening as llm, workflow
from paper_scout.cli import main
from paper_scout.models import ResearchConfig


def test_run_resume_and_export_snapshot(seeded, research, result, monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "_call", lambda *args: result)
    monkeypatch.setattr(workflow, "configured", lambda: True)
    first = workflow.start_run(ResearchConfig(**research), max_new_calls=1, output=tmp_path / "runs")
    assert first["status"] == "awaiting_screening"
    assert Path(first["export"]["zip"]).exists()
    final = workflow.resume_run(first["run_id"], max_new_calls=2)
    assert final["status"] == "completed"
    assert final["counts"]["included"] == 3
    assert final["screening"]["cached"] == 1
    assert final["screening"]["attempted"] == 2
    assert json.loads((Path(final["output"]) / "run.json").read_text())["run_id"] == first["run_id"]


def test_zero_budget_and_cli_json(seeded, research, tmp_path, capsys, monkeypatch):
    path = tmp_path / "research.json"
    path.write_text(json.dumps(research))
    def deny(*args):
        pytest.fail("Zero-budget run made a model call")
    monkeypatch.setattr(llm, "_call", deny)
    assert main(["run", "--config", str(path)]) == 0
    state = json.loads(capsys.readouterr().out)
    assert state["screening"]["attempted"] == 0
    assert state["status"] == "awaiting_screening"
    assert main(["status", "--run-id", state["run_id"]]) == 0
    assert json.loads(capsys.readouterr().out)["run_id"] == state["run_id"]
    dest = tmp_path / "copied"
    assert main(["export", "--run-id", state["run_id"], "--output", str(dest)]) == 0
    capsys.readouterr()
    assert (dest / "paperscout.zip").is_file()


def test_resume_rejects_changed_corpus(seeded, research, tmp_path):
    state = workflow.start_run(ResearchConfig(**research))
    paper = db.load_papers()[0]
    db.update_paper_metadata(paper["id"], {"abstract": paper["abstract"] + " changed"})
    with pytest.raises(workflow.WorkflowError, match="论文库内容已变化"):
        workflow.resume_run(state["run_id"])
    assert db.get_run(state["run_id"])["status"] == "failed"


def test_source_adapter_service_checkpoint(research, monkeypatch):
    from paper_scout.models import PaperRecord, SourceFetchResult
    from paper_scout import paper_sources
    papers = [PaperRecord(conference="ICLR", year=2025, track="main", acceptance_type="poster",
                          title="Graph anomaly detection", abstract="Graph learning")]
    monkeypatch.setattr(paper_sources, "fetch_source_result", lambda *args: SourceFetchResult(status="success", papers=papers, raw_count=1, filtered_count=1))
    state = workflow.start_run(ResearchConfig(**research), refresh_sources=True)
    assert state["sources"][0]["inserted"] == 1
    assert db.list_source_runs()[0]["status"] == "success"
    def deny(*args):
        pytest.fail("resume should not refetch completed source stage")
    monkeypatch.setattr(paper_sources, "fetch_source_result", deny)
    workflow.resume_run(state["run_id"])


def test_bad_config_and_unknown_run_return_json(tmp_path, capsys):
    path = tmp_path / "bad.yaml"
    path.write_text("project_name: x\nresearch_goal: ''\n")
    assert main(["run", "--config", str(path)]) == 1
    assert "error" in json.loads(capsys.readouterr().out)
    assert main(["status", "--run-id", "does-not-exist"]) == 1
    assert "Unknown run" in json.loads(capsys.readouterr().out)["error"]


def test_hybrid_does_not_silently_degrade(seeded, research, monkeypatch):
    monkeypatch.setattr(workflow, "doctor", lambda: {"semantic_available": False})
    with pytest.raises(workflow.WorkflowError, match="语义依赖未安装"):
        workflow.start_run(ResearchConfig(**{**research, "retrieval": "hybrid"}))
