import pytest
from paper_scout import config, database, llm_screening


@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "test.db")
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "test.db")
    monkeypatch.setattr(llm_screening, "LLM_MODEL", "test-model")
    monkeypatch.setattr(config, "LLM_MODEL", "test-model")
    database.init_db()
    # Never send accidental real network requests in the test suite.
    import httpx
    def deny(*args, **kwargs):
        raise AssertionError("Network access is forbidden in offline tests")
    monkeypatch.setattr(httpx.Client, "send", deny)


@pytest.fixture
def research():
    return dict(project_name="test", research_goal="graph anomaly detection", conferences=["ICLR"], years=[2025],
                required_keywords="graph", include_no_abstract=True, retrieval="lexical")


@pytest.fixture
def seeded(research):
    from paper_scout.models import PaperRecord
    from paper_scout.prefilter import high_recall_prefilter, save_prefilter_results
    papers = [PaperRecord(conference="ICLR", year=2025, track="main", acceptance_type="poster",
                          title=f"Graph anomaly detection {i}", abstract="We study graph anomaly detection. " + "x" * 250 + str(i))
              for i in range(3)]
    database.upsert_papers(papers)
    _, config_id, _, _ = database.save_project_version(research)
    cfg = database.get_config_version(config_id)
    rows = database.load_papers()
    save_prefilter_results(cfg, high_recall_prefilter(rows, cfg))
    return cfg, database.list_screening_records(config_id)


@pytest.fixture
def result():
    return dict(abstract_screen_decision="纳入候选", relevance_score=4, confidence=0.8, topic_match=4,
                method_clarity=3, matched_criteria=["graph"], missing_information=[], screening_reason="主题符合",
                next_check="manual_review", evidence=[dict(criterion="graph", field="abstract", quote="graph anomaly detection")])
