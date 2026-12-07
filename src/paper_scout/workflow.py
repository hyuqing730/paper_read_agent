"""Application services shared by the CLI and Streamlit. No UI dependencies."""
from __future__ import annotations

import importlib.util
import json
import platform
import uuid
from pathlib import Path
from typing import Any

from . import __version__
from . import config as settings
from .database import (
    get_config_version, get_papers_needing_enrichment, get_run, init_db, list_screening_records,
    load_papers, record_source_run, save_project_version, save_run, upsert_papers,
)
from .decisions import decision_groups
from .exporters import build_export_tables, build_export_zip, csv_bytes
from .llm_screening import batch_abstract_screen, configured
from .models import ResearchConfig
from .utils import now_iso, stable_hash


class WorkflowError(RuntimeError):
    def __init__(self, run_id: str, message: str):
        self.run_id = run_id
        super().__init__(message)


def doctor() -> dict[str, Any]:
    semantic = all(importlib.util.find_spec(name) is not None for name in ("sentence_transformers", "numpy"))
    return {
        "version": __version__, "python": platform.python_version(), "database": str(settings.DB_PATH),
        "data_dir": str(settings.DATA_DIR), "llm_configured": configured(),
        "semantic_available": semantic, "ui_available": importlib.util.find_spec("streamlit") is not None,
        "note": "No network requests or model downloads performed. API credentials and live sources are not validated.",
    }


def sync_sources(conferences: list[str], years: list[int], progress=None) -> list[dict[str, Any]]:
    from .paper_sources import fetch_source_result
    from .models import SourceFetchResult
    output = []
    for conference in conferences:
        for year in years:
            started = now_iso()
            try:
                result = fetch_source_result(conference, year)
                counts = upsert_papers(result.papers)
            except Exception as exc:
                result = SourceFetchResult(status="request_failed", error_type=type(exc).__name__, error_message=str(exc))
                counts = {"inserted": 0, "updated": 0, "skipped": 0}
            record_source_run(
                conference, year, result.status, result.filtered_count, counts["inserted"], counts["updated"], counts["skipped"],
                int(result.status not in {"success", "partial_success", "needs_verification"}), result.error_message or "", started,
                source_url=result.source_url, http_status=result.http_status, raw_count=result.raw_count,
                filtered_count=result.filtered_count, error_type=result.error_type, error_message=result.error_message,
                response_content_type=result.response_content_type, elapsed_seconds=result.elapsed_seconds,
                adapter_name=result.adapter_name, adapter_version=result.adapter_version, checked_at=result.checked_at,
            )
            row = {"conference": conference, "year": year, **result.to_dict(include_papers=False), **counts}
            output.append(row)
            if progress:
                progress(len(output), len(conferences) * len(years), row)
    return output


def enrich_library(config: dict[str, Any], limit: int, mode: str = "fast", progress=None) -> dict[str, Any]:
    from .metadata_enrichment import enrich_batch
    papers = get_papers_needing_enrichment(config["conferences"], config["years"], limit=limit)
    return enrich_batch(papers, limit=limit, mode=mode, progress=progress) if limit else {"total": 0}


def prepare_index(papers: list[dict[str, Any]], progress=None) -> dict[str, Any]:
    from .vector_store import build_index
    from .database import update_vector_index_status
    totals = {"indexed": 0, "skipped": 0, "errors": 0}
    for start in range(0, len(papers), 256):
        result = build_index(papers[start:start + 256])
        for key in totals:
            totals[key] += result[key]
        if result["errors"]:
            raise RuntimeError(result.get("error", "Vector indexing failed"))
        if progress:
            progress(min(start + 256, len(papers)), len(papers), totals)
    for conf, year in {(p["conference"], p["year"]) for p in papers}:
        subset = [p for p in papers if p["conference"] == conf and p["year"] == year]
        update_vector_index_status(conf, year, len(subset), "title_abstract" if all(p["abstract"].strip() for p in subset) else "mixed", "built")
    return totals


def retrieve_candidates(config: dict[str, Any], retrieval: str = "hybrid") -> dict[str, Any]:
    from .prefilter import high_recall_prefilter, save_prefilter_results
    papers = load_papers(config["conferences"], config["years"])
    if not papers:
        raise ValueError("论文库为空。请先更新数据源，或 run --refresh-sources。")
    semantic = []
    if retrieval == "hybrid":
        if not doctor()["semantic_available"]:
            raise RuntimeError("语义依赖未安装：pip install -e '.[semantic]'；或在配置中明确选择 retrieval: lexical。")
        from .vector_store import search
        prepare_index(papers)
        query = " ".join(str(config.get(k, "")) for k in ("research_goal", "required_keywords", "method_taxonomy"))
        semantic = search(query, config.get("top_k", 500), config["conferences"], config["years"])
    rows = high_recall_prefilter(papers, config, semantic)
    save_prefilter_results(config, rows)
    return {"library_count": len(papers), "candidate_count": len(rows), "retrieval": retrieval,
            "missing_abstract_count": sum(not p["abstract"].strip() for p in papers),
            "candidate_paper_ids": [r["id"] for r in rows], "corpus_hash": corpus_hash(papers)}


def corpus_hash(papers: list[dict[str, Any]]) -> str:
    return stable_hash({"papers": sorted((p["id"], p["title"], p["abstract"]) for p in papers)})


def screen_candidates(config: dict[str, Any], max_new_calls: int, force: bool = False,
                      progress=None, paper_ids: list[int] | None = None) -> dict[str, int]:
    records = list_screening_records(config["id"])
    if paper_ids is not None:
        allowed = set(paper_ids)
        records = [r for r in records if r["paper_id"] in allowed]
    records = [r for r in records if r.get("prefilter_decision") in {"PREFILTER_INCLUDED", "PREFILTER_PENDING", "PREFILTER_MISSING_ABSTRACT"}
               and not (r.get("manual_decision") or r.get("final_decision"))]
    if max_new_calls and not configured():
        raise RuntimeError("LLM 未配置；先运行 paper-scout doctor。max-new-calls=0 可只检索或复用缓存。")
    return batch_abstract_screen(records, config, progress=progress, force=force, max_new_calls=max_new_calls)


def _write_json(path: Path, value: Any) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def export_config(config_id: int, output: Path, paper_ids: list[int] | None = None) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    tables = build_export_tables(config_id, paper_ids)
    for name, rows in tables.items():
        (output / name).write_bytes(csv_bytes(rows))
    (output / "paperscout.zip").write_bytes(build_export_zip(config_id, paper_ids))
    return {"directory": str(output.resolve()), "tables": {name: len(rows) for name, rows in tables.items()},
            "zip": str((output / "paperscout.zip").resolve())}


def start_run(research: ResearchConfig, *, max_new_calls: int = 0, refresh_sources: bool = False,
              enrich_limit: int = 0, output: Path | None = None) -> dict[str, Any]:
    init_db()
    data = {**research.model_dump(), "model_name": settings.LLM_MODEL, "model_provider": settings.LLM_PROVIDER}
    _, config_id, _, _ = save_project_version(data)
    run_id = uuid.uuid4().hex
    state = {
        "run_id": run_id, "config_version_id": config_id, "research": research.model_dump(),
        "created_at": now_iso(), "status": "created", "completed_stages": [],
        "refresh_sources": refresh_sources, "enrich_limit": enrich_limit,
        "output": str(((output or settings.DATA_DIR / "runs") / run_id).resolve()),
        "version": __version__, "model_name": settings.LLM_MODEL,
    }
    save_run(state)
    return resume_run(run_id, max_new_calls=max_new_calls)


def resume_run(run_id: str, *, max_new_calls: int = 0) -> dict[str, Any]:
    init_db()
    state = get_run(run_id)
    config = get_config_version(state["config_version_id"])
    if state["model_name"] != settings.LLM_MODEL:
        raise WorkflowError(run_id, "模型配置已改变，请创建新运行以保留原运行记录。")
    state["status"] = "running"
    state.pop("error", None)
    save_run(state)
    try:
        if "sources" not in state["completed_stages"]:
            if state["refresh_sources"]:
                state["sources"] = sync_sources(config["conferences"], config["years"])
                state["coverage_warnings"] = [
                    {"conference": r["conference"], "year": r["year"], "status": r["status"]}
                    for r in state["sources"] if r["status"] != "success"
                ]
            state["completed_stages"].append("sources")
            save_run(state)
        if "enrichment" not in state["completed_stages"]:
            if state["enrich_limit"]:
                state["enrichment"] = enrich_library(config, state["enrich_limit"])
            state["completed_stages"].append("enrichment")
            save_run(state)
        if "retrieval" not in state["completed_stages"]:
            state["retrieval"] = retrieve_candidates(config, state["research"]["retrieval"])
            state["completed_stages"].append("retrieval")
            save_run(state)
        elif corpus_hash(load_papers(config["conferences"], config["years"])) != state["retrieval"]["corpus_hash"]:
            raise ValueError("论文库内容已变化，请创建新运行；旧运行的导出保留。")
        state["screening"] = screen_candidates(config, max_new_calls, paper_ids=state["retrieval"]["candidate_paper_ids"])
        allowed = set(state["retrieval"]["candidate_paper_ids"])
        groups = decision_groups([r for r in list_screening_records(config["id"]) if r["paper_id"] in allowed])
        state["counts"] = {key: len(rows) for key, rows in groups.items()}
        stats = state["screening"]
        state["status"] = ("screening_failed" if stats["failed"] else "awaiting_screening" if stats["deferred"]
                           else "needs_metadata" if state["counts"]["missing_abstract"] else "completed")
        state["export"] = export_config(config["id"], Path(state["output"]), list(allowed))
        state["updated_at"] = now_iso()
        _write_json(Path(state["output"]) / "run.json", state)
        save_run(state)
        return state
    except Exception as exc:
        state["status"] = "failed"
        state["error"] = f"{type(exc).__name__}: {exc}"
        save_run(state)
        raise WorkflowError(run_id, str(exc)) from exc
