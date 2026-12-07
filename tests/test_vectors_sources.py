import json
from pathlib import Path
import numpy as np
import pytest
from paper_scout import vector_store as vs, paper_sources


@pytest.fixture
def numpy_store(tmp_path, monkeypatch):
    monkeypatch.setattr(vs, "CHROMA_AVAILABLE", False)
    monkeypatch.setattr(vs, "VECTOR_DB_DIR", tmp_path)
    monkeypatch.setattr(vs, "NP_INDEX_PATH", tmp_path / "index.npz")
    monkeypatch.setattr(vs, "compute_embeddings", lambda texts: np.array([[1., len(t)] for t in texts]))
    return vs


def test_numpy_updates_changed_abstract_without_duplicates(numpy_store):
    paper = dict(id=1, title="Graph learning", abstract="", conference="ICLR", year=2025)
    assert vs.build_index([paper])["indexed"] == 1
    assert vs.build_index([paper])["skipped"] == 1
    before = vs._load_np_index()["embeddings"].copy()
    paper["abstract"] = "New abstract changes embedding input"
    assert vs.build_index([paper])["indexed"] == 1
    current = vs._load_np_index()
    assert len(current["ids"]) == 1
    assert not np.allclose(before, current["embeddings"])
    assert paper["abstract"] in current["documents"][0]


def test_chroma_upserts_changed_text(monkeypatch):
    paper = dict(id=1, title="Graph learning", abstract="new abstract", conference="ICLR", year=2025)
    class Collection:
        def get(self, **kwargs):
            return {"ids": ["1"], "documents": ["old text"]}
        def upsert(self, **kwargs):
            self.saved = kwargs
    collection = Collection()
    monkeypatch.setattr(vs, "CHROMA_AVAILABLE", True)
    monkeypatch.setattr(vs, "_get_collection", lambda: collection)
    monkeypatch.setattr(vs, "compute_embeddings", lambda texts: np.array([[1., 2.]]))
    assert vs.build_index([paper])["indexed"] == 1
    assert "new abstract" in collection.saved["documents"][0]


def test_local_openreview_absolute_data_path(tmp_path, monkeypatch):
    monkeypatch.setattr(paper_sources, "RAW_SOURCE_DIR", tmp_path)
    (tmp_path / "iclr_2025_sample.json").write_text(json.dumps({"notes": [{"id": "sample"}]}))
    source = paper_sources.ICLROpenReviewSource()
    notes, path, error = source._load_local_notes(2025)
    assert notes == [{"id": "sample"}]
    assert Path(path).is_absolute() and error is None


def test_icml_parser_returns_http_status(monkeypatch):
    import httpx
    html = '''<div class="paper"><p class="title">Graph learning</p>
    <p class="details"><span class="authors">A, B</span></p>
    <p class="links"><a href="paper.html">abs</a></p></div>'''
    monkeypatch.setattr(paper_sources, "request", lambda *a, **k: httpx.Response(200, text=html, headers={"content-type": "text/html"}))
    result = paper_sources.ICMLPMLRSource().fetch("ICML", 2025)
    assert result.status == "success" and result.http_status == 200
    assert result.papers[0].title == "Graph learning"
