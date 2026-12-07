from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from typing import Any, Iterable

from .config import DB_PATH
from .models import PaperRecord
from .utils import json_dumps, json_loads, normalize_title, now_iso, stable_hash

SCHEMA_VERSION = 4


@contextmanager
def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=60)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA journal_mode=WAL")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    with connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS app_meta(
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS papers(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conference TEXT NOT NULL,
                year INTEGER NOT NULL,
                track TEXT NOT NULL DEFAULT '',
                acceptance_type TEXT NOT NULL DEFAULT '',
                title TEXT NOT NULL,
                normalized_title TEXT NOT NULL,
                authors_json TEXT NOT NULL DEFAULT '[]',
                abstract TEXT NOT NULL DEFAULT '',
                abstract_source TEXT NOT NULL DEFAULT '',
                abstract_status TEXT NOT NULL DEFAULT 'missing',
                doi TEXT NOT NULL DEFAULT '',
                doi_source TEXT NOT NULL DEFAULT '',
                paper_url TEXT NOT NULL DEFAULT '',
                pdf_url TEXT NOT NULL DEFAULT '',
                pdf_source TEXT NOT NULL DEFAULT '',
                source_name TEXT NOT NULL DEFAULT '',
                source_url TEXT NOT NULL DEFAULT '',
                external_id TEXT NOT NULL DEFAULT '',
                source_note TEXT NOT NULL DEFAULT '',
                accepted_verified INTEGER NOT NULL DEFAULT 1,
                verification_method TEXT NOT NULL DEFAULT '',
                metadata_status TEXT NOT NULL DEFAULT 'METADATA_READY',
                enrichment_status TEXT NOT NULL DEFAULT 'not_started',
                enrichment_error TEXT NOT NULL DEFAULT '',
                enriched_at TEXT,
                evidence_level TEXT NOT NULL DEFAULT 'title_only',
                embedding_source TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(conference, year, normalized_title)
            );
            CREATE INDEX IF NOT EXISTS idx_papers_conf_year ON papers(conference, year);
            CREATE INDEX IF NOT EXISTS idx_papers_doi ON papers(doi);
            CREATE INDEX IF NOT EXISTS idx_papers_external ON papers(external_id);
            CREATE INDEX IF NOT EXISTS idx_papers_abstract_status ON papers(abstract_status);

            CREATE TABLE IF NOT EXISTS source_runs(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conference TEXT NOT NULL,
                year INTEGER NOT NULL,
                status TEXT NOT NULL,
                fetched_count INTEGER NOT NULL DEFAULT 0,
                inserted_count INTEGER NOT NULL DEFAULT 0,
                updated_count INTEGER NOT NULL DEFAULT 0,
                skipped_count INTEGER NOT NULL DEFAULT 0,
                failed_count INTEGER NOT NULL DEFAULT 0,
                message TEXT NOT NULL DEFAULT '',
                started_at TEXT NOT NULL,
                finished_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS enrichment_attempts(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                paper_id INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
                provider TEXT NOT NULL,
                status TEXT NOT NULL,
                message TEXT NOT NULL DEFAULT '',
                matched_title TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_enrichment_paper ON enrichment_attempts(paper_id);

            CREATE TABLE IF NOT EXISTS projects(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                project_name TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS screening_config_versions(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                version INTEGER NOT NULL,
                research_goal TEXT NOT NULL DEFAULT '',
                include_criteria TEXT NOT NULL DEFAULT '',
                exclude_criteria TEXT NOT NULL DEFAULT '',
                required_keywords TEXT NOT NULL DEFAULT '',
                optional_keywords TEXT NOT NULL DEFAULT '',
                negative_keywords TEXT NOT NULL DEFAULT '',
                synonyms TEXT NOT NULL DEFAULT '',
                abbreviations TEXT NOT NULL DEFAULT '',
                method_taxonomy TEXT NOT NULL DEFAULT '',
                conferences_json TEXT NOT NULL DEFAULT '[]',
                years_json TEXT NOT NULL DEFAULT '[]',
                include_no_abstract INTEGER NOT NULL DEFAULT 0,
                prefilter_limit INTEGER NOT NULL DEFAULT 500,
                top_k INTEGER NOT NULL DEFAULT 500,
                screening_prompt TEXT NOT NULL DEFAULT '',
                prompt_version TEXT NOT NULL DEFAULT 'v1',
                model_provider TEXT NOT NULL DEFAULT '',
                model_name TEXT NOT NULL DEFAULT '',
                config_hash TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(project_id, version),
                UNIQUE(project_id, config_hash)
            );
            CREATE INDEX IF NOT EXISTS idx_config_project ON screening_config_versions(project_id, version);

            CREATE TABLE IF NOT EXISTS screening_records(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                config_version_id INTEGER NOT NULL REFERENCES screening_config_versions(id) ON DELETE CASCADE,
                paper_id INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
                screening_stage TEXT NOT NULL DEFAULT 'metadata',
                evidence_level TEXT NOT NULL DEFAULT 'title_only',
                next_check TEXT NOT NULL DEFAULT '',
                semantic_score REAL NOT NULL DEFAULT 0,
                bm25_score REAL NOT NULL DEFAULT 0,
                keyword_score REAL NOT NULL DEFAULT 0,
                combined_recall_score REAL NOT NULL DEFAULT 0,
                prefilter_score REAL NOT NULL DEFAULT 0,
                matched_keywords_json TEXT NOT NULL DEFAULT '[]',
                matched_synonyms_json TEXT NOT NULL DEFAULT '[]',
                prefilter_decision TEXT NOT NULL DEFAULT '',
                title_screen_decision TEXT NOT NULL DEFAULT '',
                abstract_screen_decision TEXT NOT NULL DEFAULT '',
                method_screen_decision TEXT NOT NULL DEFAULT '',
                reproducibility_decision TEXT NOT NULL DEFAULT '',
                final_decision TEXT,
                relevance_score REAL NOT NULL DEFAULT 0,
                confidence REAL NOT NULL DEFAULT 0,
                topic_match INTEGER NOT NULL DEFAULT 0,
                method_clarity INTEGER NOT NULL DEFAULT 0,
                abstract_matched_criteria_json TEXT NOT NULL DEFAULT '[]',
                abstract_missing_information_json TEXT NOT NULL DEFAULT '[]',
                abstract_reason TEXT NOT NULL DEFAULT '',
                abstract_model_name TEXT NOT NULL DEFAULT '',
                abstract_error TEXT NOT NULL DEFAULT '',
                manual_review_status TEXT NOT NULL DEFAULT 'not_reviewed',
                manual_decision TEXT,
                manual_reason TEXT NOT NULL DEFAULT '',
                reviewed_at TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(config_version_id, paper_id)
            );
            CREATE INDEX IF NOT EXISTS idx_screening_config ON screening_records(config_version_id);
            CREATE INDEX IF NOT EXISTS idx_screening_stage ON screening_records(screening_stage);

            CREATE TABLE IF NOT EXISTS vector_index_status(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conference TEXT NOT NULL,
                year INTEGER NOT NULL,
                indexed_count INTEGER NOT NULL DEFAULT 0,
                embedding_source TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'not_built',
                error_message TEXT NOT NULL DEFAULT '',
                built_at TEXT,
                UNIQUE(conference, year)
            );

            CREATE TABLE IF NOT EXISTS llm_cache(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                cache_key TEXT NOT NULL UNIQUE,
                result_json TEXT NOT NULL,
                model_name TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );
            """
        )
        row = conn.execute("SELECT value FROM app_meta WHERE key='schema_version'").fetchone()
        version = int(row[0]) if row else 0
        if version > SCHEMA_VERSION:
            raise RuntimeError("Database is newer than this PaperScout installation")
        if version < 3:
            _migrate_source_runs(conn)
            _repair_legacy_not_published_runs(conn)
            _migrate_title_abstract_only_flow(conn)
        if version < 4:
            _migrate_screening_v4(conn)
        conn.execute(
            "INSERT INTO app_meta(key,value) VALUES('schema_version',?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (str(SCHEMA_VERSION),),
        )


def _migrate_screening_v4(conn: sqlite3.Connection) -> None:
    _add_column_if_missing(conn, "screening_config_versions", "retrieval", "TEXT NOT NULL DEFAULT 'hybrid'")
    for column, definition in {
        "screening_status": "TEXT NOT NULL DEFAULT 'pending'",
        "screening_fingerprint": "TEXT NOT NULL DEFAULT ''",
        "screening_evidence_json": "TEXT NOT NULL DEFAULT '[]'",
        "screening_provenance_json": "TEXT NOT NULL DEFAULT '{}'",
    }.items():
        _add_column_if_missing(conn, "screening_records", column, definition)
    # Preserve legacy judgments for inspection, but do not trust them as reusable cache.
    conn.execute("UPDATE screening_records SET screening_status=CASE WHEN abstract_error!='' THEN 'failed' WHEN abstract_reason!='' THEN 'legacy' ELSE 'pending' END")
    conn.execute("""CREATE TABLE IF NOT EXISTS workflow_runs(
        id TEXT PRIMARY KEY,
        config_version_id INTEGER NOT NULL REFERENCES screening_config_versions(id),
        state_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )""")


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}


def _add_column_if_missing(conn: sqlite3.Connection, table: str, column: str, definition: str) -> None:
    if column not in _table_columns(conn, table):
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def _migrate_source_runs(conn: sqlite3.Connection) -> None:
    columns = {
        "source_url": "TEXT NOT NULL DEFAULT ''",
        "http_status": "INTEGER",
        "raw_count": "INTEGER NOT NULL DEFAULT 0",
        "filtered_count": "INTEGER NOT NULL DEFAULT 0",
        "saved_count": "INTEGER NOT NULL DEFAULT 0",
        "error_type": "TEXT NOT NULL DEFAULT ''",
        "error_message": "TEXT NOT NULL DEFAULT ''",
        "response_content_type": "TEXT NOT NULL DEFAULT ''",
        "elapsed_seconds": "REAL NOT NULL DEFAULT 0",
        "adapter_name": "TEXT NOT NULL DEFAULT ''",
        "adapter_version": "TEXT NOT NULL DEFAULT ''",
        "checked_at": "TEXT NOT NULL DEFAULT ''",
    }
    for column, definition in columns.items():
        _add_column_if_missing(conn, "source_runs", column, definition)
    conn.execute(
        """UPDATE source_runs
        SET raw_count=CASE WHEN raw_count=0 THEN fetched_count ELSE raw_count END,
            filtered_count=CASE WHEN filtered_count=0 THEN fetched_count ELSE filtered_count END,
            saved_count=CASE WHEN saved_count=0 THEN inserted_count + updated_count + skipped_count ELSE saved_count END,
            error_message=CASE WHEN error_message='' THEN message ELSE error_message END,
            checked_at=CASE WHEN checked_at='' THEN finished_at ELSE checked_at END"""
    )


def _repair_legacy_not_published_runs(conn: sqlite3.Connection) -> None:
    conn.execute(
        """UPDATE source_runs
        SET status='needs_verification',
            error_type=CASE WHEN error_type='' THEN 'legacy_not_published' ELSE error_type END,
            error_message=CASE WHEN error_message='' THEN message ELSE error_message END
        WHERE status='not_published' AND fetched_count=0"""
    )


def _migrate_title_abstract_only_flow(conn: sqlite3.Connection) -> None:
    conn.execute(
        """UPDATE screening_records
        SET abstract_screen_decision='可能相关',
            next_check='manual_review',
            updated_at=?
        WHERE abstract_screen_decision IN ('进入全文核验','低优先级候选')""",
        (now_iso(),),
    )
    conn.execute(
        """UPDATE screening_records
        SET next_check=CASE
                WHEN abstract_screen_decision='待补摘要' THEN 'abstract_missing'
                WHEN abstract_screen_decision='排除候选' THEN 'none'
                ELSE 'manual_review'
            END,
            screening_stage=CASE
                WHEN screening_stage IN ('fulltext_acquisition','method_screening','reproducibility_screening') THEN 'abstract_screening'
                ELSE screening_stage
            END,
            evidence_level=CASE
                WHEN evidence_level IN ('fulltext_partial','fulltext_method','fulltext_experiment','fulltext_complete') THEN 'title_abstract'
                ELSE evidence_level
            END,
            updated_at=?
        WHERE next_check IN ('find_abstract_or_pdf','read_pdf_method','acquire_pdf','method_screening')
           OR screening_stage IN ('fulltext_acquisition','method_screening','reproducibility_screening')""",
        (now_iso(),),
    )


def reset_database() -> None:
    if DB_PATH.exists():
        DB_PATH.unlink()
    init_db()


def record_source_run(
    conference: str,
    year: int,
    status: str,
    fetched: int,
    inserted: int,
    updated: int,
    skipped: int,
    failed: int,
    message: str,
    started_at: str,
    *,
    source_url: str = "",
    http_status: int | None = None,
    raw_count: int | None = None,
    filtered_count: int | None = None,
    error_type: str | None = None,
    error_message: str | None = None,
    response_content_type: str = "",
    elapsed_seconds: float = 0.0,
    adapter_name: str = "",
    adapter_version: str = "",
    checked_at: str = "",
) -> None:
    finished_at = now_iso()
    raw = fetched if raw_count is None else raw_count
    filtered = fetched if filtered_count is None else filtered_count
    saved = inserted + updated + skipped
    with connect() as conn:
        conn.execute(
            """INSERT INTO source_runs(
                conference,year,status,fetched_count,inserted_count,updated_count,skipped_count,failed_count,
                message,started_at,finished_at,source_url,http_status,raw_count,filtered_count,saved_count,
                error_type,error_message,response_content_type,elapsed_seconds,adapter_name,adapter_version,checked_at
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                conference,
                year,
                status,
                fetched,
                inserted,
                updated,
                skipped,
                failed,
                message,
                started_at,
                finished_at,
                source_url,
                http_status,
                raw,
                filtered,
                saved,
                error_type or "",
                error_message or message or "",
                response_content_type,
                elapsed_seconds,
                adapter_name,
                adapter_version,
                checked_at or finished_at,
            ),
        )


def list_source_runs(limit: int = 200) -> list[dict[str, Any]]:
    with connect() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM source_runs ORDER BY id DESC LIMIT ?", (limit,))]


def find_paper(record: PaperRecord, connection=None) -> dict[str, Any] | None:
    from contextlib import nullcontext
    with nullcontext(connection) if connection is not None else connect() as conn:
        if record.doi:
            row = conn.execute("SELECT * FROM papers WHERE doi=?", (record.doi,)).fetchone()
            if row:
                return dict(row)
        if record.external_id:
            row = conn.execute("SELECT * FROM papers WHERE external_id=?", (record.external_id,)).fetchone()
            if row:
                return dict(row)
        normalized = normalize_title(record.title)
        row = conn.execute(
            "SELECT * FROM papers WHERE conference=? AND year=? AND normalized_title=?",
            (record.conference, record.year, normalized),
        ).fetchone()
        if row:
            return dict(row)
    return None


def upsert_papers(records: Iterable[PaperRecord]) -> dict[str, int]:
    inserted = updated = skipped = 0
    ts = now_iso()
    with connect() as conn:
        for paper in records:
            existing = find_paper(paper, conn)
            evidence = "title_abstract" if paper.abstract.strip() else "title_only"
            abstract_status = "original" if paper.abstract.strip() else "missing"
            accepted_verified_int = 1 if paper.accepted_verified else 0
            if existing:
                old = existing
                abstract = paper.abstract if len(paper.abstract.strip()) > len((old["abstract"] or "").strip()) else old["abstract"]
                abstract_source = paper.abstract_source if abstract == paper.abstract and paper.abstract else old["abstract_source"]
                abstract_status = "original" if abstract.strip() else old.get("abstract_status", "missing")
                conn.execute(
                    """UPDATE papers SET track=?,acceptance_type=?,authors_json=?,abstract=?,abstract_source=?,abstract_status=?,doi=?,paper_url=?,pdf_url=?,source_name=?,source_url=?,external_id=?,source_note=?,accepted_verified=?,verification_method=?,evidence_level=?,updated_at=? WHERE id=?""",
                    (
                        paper.track or old["track"],
                        paper.acceptance_type or old["acceptance_type"],
                        json_dumps(paper.authors) if paper.authors else old["authors_json"],
                        abstract,
                        abstract_source,
                        abstract_status,
                        paper.doi or old["doi"],
                        paper.paper_url or old["paper_url"],
                        paper.pdf_url or old["pdf_url"],
                        paper.source_name or old["source_name"],
                        paper.source_url or old["source_url"],
                        paper.external_id or old["external_id"],
                        paper.source_note or old["source_note"],
                        accepted_verified_int,
                        paper.verification_method or old.get("verification_method", ""),
                        "title_abstract" if abstract.strip() else evidence,
                        ts,
                        old["id"],
                    ),
                )
                if abstract != old["abstract"]:
                    _invalidate_screening(conn, old["id"])
                updated += 1
            else:
                normalized = normalize_title(paper.title)
                conn.execute(
                    """INSERT INTO papers(conference,year,track,acceptance_type,title,normalized_title,authors_json,abstract,abstract_source,abstract_status,doi,paper_url,pdf_url,source_name,source_url,external_id,source_note,accepted_verified,verification_method,metadata_status,evidence_level,embedding_source,created_at,updated_at)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        paper.conference,
                        paper.year,
                        paper.track,
                        paper.acceptance_type,
                        paper.title,
                        normalized,
                        json_dumps(paper.authors),
                        paper.abstract,
                        paper.abstract_source,
                        abstract_status,
                        paper.doi,
                        paper.paper_url,
                        paper.pdf_url,
                        paper.source_name,
                        paper.source_url,
                        paper.external_id,
                        paper.source_note,
                        accepted_verified_int,
                        paper.verification_method,
                        "METADATA_READY",
                        evidence,
                        "title_abstract" if abstract_status == "original" else "title_only",
                        ts,
                        ts,
                    ),
                )
                inserted += 1
    return {"inserted": inserted, "updated": updated, "skipped": skipped, "processed": inserted + updated + skipped}


def get_paper(paper_id: int) -> dict[str, Any] | None:
    with connect() as conn:
        row = conn.execute("SELECT * FROM papers WHERE id=?", (paper_id,)).fetchone()
    return _decode_paper(dict(row)) if row else None


def load_papers(
    conferences: list[str] | None = None,
    years: list[int] | None = None,
    keyword: str = "",
    abstract_state: str = "all",
    limit: int | None = None,
) -> list[dict[str, Any]]:
    sql = "SELECT * FROM papers WHERE 1=1"
    args: list[Any] = []
    if conferences:
        sql += f" AND conference IN ({','.join('?' for _ in conferences)})"
        args.extend(conferences)
    if years:
        sql += f" AND year IN ({','.join('?' for _ in years)})"
        args.extend(years)
    if keyword.strip():
        term = f"%{keyword.strip()}%"
        sql += " AND (title LIKE ? OR abstract LIKE ? OR authors_json LIKE ?)"
        args.extend([term, term, term])
    if abstract_state == "with":
        sql += " AND TRIM(abstract)<>''"
    elif abstract_state == "missing":
        sql += " AND TRIM(abstract)=''"
    sql += " ORDER BY conference, year DESC, title"
    if limit:
        sql += " LIMIT ?"
        args.append(limit)
    with connect() as conn:
        return [_decode_paper(dict(r)) for r in conn.execute(sql, args)]


def load_papers_for_embedding(
    conferences: list[str] | None = None,
    years: list[int] | None = None,
    with_abstract_only: bool = False,
) -> list[dict[str, Any]]:
    sql = "SELECT * FROM papers WHERE 1=1"
    args: list[Any] = []
    if conferences:
        sql += f" AND conference IN ({','.join('?' for _ in conferences)})"
        args.extend(conferences)
    if years:
        sql += f" AND year IN ({','.join('?' for _ in years)})"
        args.extend(years)
    if with_abstract_only:
        sql += " AND TRIM(abstract)<>''"
    sql += " ORDER BY conference, year DESC, title"
    with connect() as conn:
        return [_decode_paper(dict(r)) for r in conn.execute(sql, args)]


def _decode_paper(row: dict[str, Any]) -> dict[str, Any]:
    row["authors"] = json_loads(row.pop("authors_json", "[]"), [])
    return row


def update_paper_metadata(paper_id: int, values: dict[str, Any]) -> None:
    allowed = {"abstract", "abstract_source", "abstract_status", "doi", "doi_source", "paper_url", "pdf_url", "pdf_source", "source_note", "enrichment_status", "enrichment_error", "enriched_at"}
    fields = [(k, v) for k, v in values.items() if k in allowed and v not in (None, "")]
    if not fields:
        return
    set_sql = ",".join(f"{k}=?" for k, _ in fields)
    args = [v for _, v in fields]
    if any(k == "abstract" and str(v).strip() for k, v in fields):
        set_sql += ",evidence_level='title_abstract'"
        set_sql += ",embedding_source='title_abstract'"
    set_sql += ",updated_at=?"
    args.extend([now_iso(), paper_id])
    with connect() as conn:
        previous = conn.execute("SELECT abstract FROM papers WHERE id=?", (paper_id,)).fetchone()
        conn.execute(f"UPDATE papers SET {set_sql} WHERE id=?", args)
        if previous and "abstract" in values and values["abstract"] != previous["abstract"]:
            _invalidate_screening(conn, paper_id)


def log_enrichment(paper_id: int, provider: str, status: str, message: str = "", matched_title: str = "") -> None:
    with connect() as conn:
        conn.execute(
            "INSERT INTO enrichment_attempts(paper_id,provider,status,message,matched_title,created_at) VALUES(?,?,?,?,?,?)",
            (paper_id, provider, status, message, matched_title, now_iso()),
        )


def save_project_version(data: dict[str, Any]) -> tuple[int, int, int, str]:
    project_name = data["project_name"].strip()
    ts = now_iso()
    config_payload = {
        "research_goal": data.get("research_goal", ""),
        "include_criteria": data.get("include_criteria", ""),
        "exclude_criteria": data.get("exclude_criteria", ""),
        "required_keywords": data.get("required_keywords", ""),
        "optional_keywords": data.get("optional_keywords", ""),
        "negative_keywords": data.get("negative_keywords", ""),
        "synonyms": data.get("synonyms", ""),
        "abbreviations": data.get("abbreviations", ""),
        "method_taxonomy": data.get("method_taxonomy", ""),
        "conferences": data.get("conferences", []),
        "years": data.get("years", []),
        "include_no_abstract": bool(data.get("include_no_abstract", False)),
        "prefilter_limit": int(data.get("prefilter_limit", 500)),
        "top_k": int(data.get("top_k", 500)),
        "screening_prompt": data.get("screening_prompt", ""),
        "prompt_version": data.get("prompt_version", "v1"),
        "model_provider": data.get("model_provider", ""),
        "model_name": data.get("model_name", ""),
        "retrieval": data.get("retrieval", "hybrid"),
    }
    config_hash = stable_hash(config_payload)
    with connect() as conn:
        conn.execute(
            "INSERT INTO projects(project_name,created_at,updated_at) VALUES(?,?,?) ON CONFLICT(project_name) DO UPDATE SET updated_at=excluded.updated_at",
            (project_name, ts, ts),
        )
        project_id = int(conn.execute("SELECT id FROM projects WHERE project_name=?", (project_name,)).fetchone()[0])
        existing = conn.execute(
            "SELECT id,version FROM screening_config_versions WHERE project_id=? AND config_hash=?",
            (project_id, config_hash),
        ).fetchone()
        if existing:
            return project_id, int(existing["id"]), int(existing["version"]), config_hash
        next_version = int(
            conn.execute("SELECT COALESCE(MAX(version),0)+1 FROM screening_config_versions WHERE project_id=?", (project_id,)).fetchone()[0]
        )
        cur = conn.execute(
            """INSERT INTO screening_config_versions(project_id,version,research_goal,include_criteria,exclude_criteria,required_keywords,optional_keywords,negative_keywords,synonyms,abbreviations,method_taxonomy,conferences_json,years_json,include_no_abstract,prefilter_limit,top_k,screening_prompt,prompt_version,model_provider,model_name,config_hash,created_at,retrieval)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                project_id,
                next_version,
                config_payload["research_goal"],
                config_payload["include_criteria"],
                config_payload["exclude_criteria"],
                config_payload["required_keywords"],
                config_payload["optional_keywords"],
                config_payload["negative_keywords"],
                config_payload["synonyms"],
                config_payload["abbreviations"],
                config_payload["method_taxonomy"],
                json_dumps(config_payload["conferences"]),
                json_dumps(config_payload["years"]),
                1 if config_payload["include_no_abstract"] else 0,
                config_payload["prefilter_limit"],
                config_payload["top_k"],
                config_payload["screening_prompt"],
                config_payload["prompt_version"],
                config_payload["model_provider"],
                config_payload["model_name"],
                config_hash,
                ts,
                config_payload["retrieval"],
            ),
        )
        return project_id, int(cur.lastrowid), next_version, config_hash


def list_projects() -> list[dict[str, Any]]:
    with connect() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM projects ORDER BY updated_at DESC")]


def list_config_versions(project_id: int) -> list[dict[str, Any]]:
    with connect() as conn:
        rows = [dict(r) for r in conn.execute("SELECT * FROM screening_config_versions WHERE project_id=? ORDER BY version DESC", (project_id,))]
    for row in rows:
        row["conferences"] = json_loads(row.pop("conferences_json"), [])
        row["years"] = json_loads(row.pop("years_json"), [])
    return rows


def get_config_version(config_version_id: int) -> dict[str, Any] | None:
    with connect() as conn:
        row = conn.execute(
            "SELECT c.*,p.project_name FROM screening_config_versions c JOIN projects p ON p.id=c.project_id WHERE c.id=?",
            (config_version_id,),
        ).fetchone()
    if not row:
        return None
    out = dict(row)
    out["conferences"] = json_loads(out.pop("conferences_json"), [])
    out["years"] = json_loads(out.pop("years_json"), [])
    return out


def upsert_prefilter_record(config: dict[str, Any], paper: dict[str, Any], result: dict[str, Any]) -> None:
    ts = now_iso()
    with connect() as conn:
        conn.execute(
            """INSERT INTO screening_records(project_id,config_version_id,paper_id,screening_stage,evidence_level,next_check,semantic_score,bm25_score,keyword_score,combined_recall_score,prefilter_score,matched_keywords_json,matched_synonyms_json,prefilter_decision,title_screen_decision,abstract_screen_decision,created_at,updated_at)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(config_version_id,paper_id) DO UPDATE SET
                screening_stage=screening_records.screening_stage,
                evidence_level=excluded.evidence_level,
                next_check=CASE WHEN screening_records.screening_status IN ('success','legacy') OR screening_records.manual_decision IS NOT NULL THEN screening_records.next_check ELSE excluded.next_check END,
                semantic_score=excluded.semantic_score,
                bm25_score=excluded.bm25_score,
                keyword_score=excluded.keyword_score,
                combined_recall_score=excluded.combined_recall_score,
                prefilter_score=excluded.prefilter_score,
                matched_keywords_json=excluded.matched_keywords_json,
                matched_synonyms_json=excluded.matched_synonyms_json,
                prefilter_decision=excluded.prefilter_decision,
                title_screen_decision=excluded.title_screen_decision,
                abstract_screen_decision=CASE WHEN screening_records.abstract_screen_decision='' THEN excluded.abstract_screen_decision ELSE screening_records.abstract_screen_decision END,
                updated_at=excluded.updated_at""",
            (
                config["project_id"],
                config["id"],
                paper["id"],
                "prefilter",
                "title_abstract" if (paper.get("abstract") or "").strip() else "title_only",
                result.get("next_check", ""),
                float(result.get("semantic_score", 0)),
                float(result.get("bm25_score", 0)),
                float(result.get("keyword_score", 0)),
                float(result.get("combined_recall_score", 0)),
                float(result.get("prefilter_score", 0)),
                json_dumps(result.get("matched_keywords", [])),
                json_dumps(result.get("matched_synonyms", [])),
                result.get("prefilter_decision", ""),
                result.get("title_screen_decision", "待定"),
                result.get("abstract_screen_decision", "待补摘要" if not (paper.get("abstract") or "").strip() else ""),
                ts,
                ts,
            ),
        )


def _invalidate_screening(conn, paper_id: int) -> None:
    conn.execute(
        """UPDATE screening_records SET screening_status='pending', screening_fingerprint='',abstract_error='',
        next_check='abstract_screening' WHERE paper_id=?""", (paper_id,),
    )


def mark_screening_pending(record_id: int, fingerprint: str) -> None:
    with connect() as conn:
        conn.execute(
            """UPDATE screening_records SET screening_status='pending',abstract_error='',next_check='abstract_screening'
            WHERE id=? AND screening_fingerprint!=? AND screening_status IN ('success','legacy')""",
            (record_id, fingerprint),
        )


def save_abstract_screening(record_id: int, result: dict[str, Any], model_name: str,
                           fingerprint: str, provenance: dict[str, Any]) -> None:
    from .models import AbstractScreenResult
    validated = AbstractScreenResult.model_validate(result).model_dump()
    with connect() as conn:
        row = conn.execute("SELECT p.abstract FROM screening_records s JOIN papers p ON p.id=s.paper_id WHERE s.id=?", (record_id,)).fetchone()
        if not row or not row["abstract"].strip():
            raise ValueError("摘要缺失保护：不得执行摘要级 LLM 判断")
        conn.execute(
            """UPDATE screening_records SET screening_stage='abstract_screening',evidence_level='title_abstract',
            abstract_screen_decision=?,relevance_score=?,confidence=?,topic_match=?,method_clarity=?,
            abstract_matched_criteria_json=?,abstract_missing_information_json=?,abstract_reason=?,next_check=?,
            abstract_model_name=?,abstract_error='',screening_status='success',screening_fingerprint=?,
            screening_evidence_json=?,screening_provenance_json=?,updated_at=? WHERE id=?""",
            (validated["abstract_screen_decision"], validated["relevance_score"], validated["confidence"],
             validated["topic_match"], validated["method_clarity"], json_dumps(validated["matched_criteria"]),
             json_dumps(validated["missing_information"]), validated["screening_reason"], validated["next_check"],
             model_name, fingerprint, json_dumps(validated["evidence"]), json_dumps(provenance), now_iso(), record_id),
        )


def save_screening_failure(record_id: int, error: str, fingerprint: str) -> None:
    with connect() as conn:
        conn.execute(
            """UPDATE screening_records SET screening_status='failed',abstract_error=?,
            screening_fingerprint=?,abstract_screen_decision='',abstract_reason='',next_check='retry_screening',
            relevance_score=0,confidence=0,topic_match=0,method_clarity=0,
            screening_evidence_json='[]',screening_provenance_json='{}',updated_at=? WHERE id=?""",
            (error, fingerprint, now_iso(), record_id),
        )


def list_screening_records(config_version_id: int, stage: str = "", decision: str = "") -> list[dict[str, Any]]:
    sql = """SELECT s.*,p.conference,p.year,p.track,p.acceptance_type,p.title,p.authors_json,p.abstract,p.abstract_source,p.abstract_status,p.doi,p.paper_url,p.pdf_url,p.source_name,p.embedding_source FROM screening_records s JOIN papers p ON p.id=s.paper_id WHERE s.config_version_id=?"""
    args: list[Any] = [config_version_id]
    if stage:
        sql += " AND s.screening_stage=?"
        args.append(stage)
    if decision:
        sql += " AND (s.abstract_screen_decision=? OR s.method_screen_decision=? OR s.final_decision=?)"
        args.extend([decision, decision, decision])
    sql += " ORDER BY s.combined_recall_score DESC,s.semantic_score DESC,s.bm25_score DESC,p.year DESC,p.title"
    with connect() as conn:
        rows = [dict(r) for r in conn.execute(sql, args)]
    for row in rows:
        row["authors"] = json_loads(row.pop("authors_json"), [])
        for key in (
            "matched_keywords_json",
            "matched_synonyms_json",
            "abstract_matched_criteria_json",
            "abstract_missing_information_json",
            "screening_evidence_json",
            "screening_provenance_json",
        ):
            row[key.removesuffix("_json")] = json_loads(row.pop(key), {} if key == "screening_provenance_json" else [])
    return rows


def set_manual_review(record_id: int, decision: str, reason: str, status: str = "reviewed") -> None:
    if decision not in {"最终纳入", "最终排除", "人工待定"}:
        raise ValueError("manual decision invalid")
    with connect() as conn:
        row = conn.execute("SELECT evidence_level FROM screening_records WHERE id=?", (record_id,)).fetchone()
        if not row:
            raise ValueError("screening record not found")
        conn.execute(
            "UPDATE screening_records SET screening_stage='completed',manual_review_status=?,manual_decision=?,manual_reason=?,reviewed_at=?,final_decision=?,next_check='',updated_at=? WHERE id=?",
            (status, decision, reason, now_iso(), decision, now_iso(), record_id),
        )


def _decode_json_columns(row: dict[str, Any]) -> dict[str, Any]:
    for key in list(row):
        if key.endswith("_json"):
            row[key.removesuffix("_json")] = json_loads(row.pop(key), {} if key == "screening_provenance_json" else [])
    return row


def library_summary() -> list[dict[str, Any]]:
    with connect() as conn:
        return [
            dict(r)
            for r in conn.execute(
                """SELECT conference,year,COUNT(*) AS papers,
                SUM(CASE WHEN TRIM(abstract)<>'' THEN 1 ELSE 0 END) AS with_abstract,
                SUM(CASE WHEN abstract_status='missing' THEN 1 ELSE 0 END) AS missing_abstract,
                SUM(CASE WHEN TRIM(doi)<>'' THEN 1 ELSE 0 END) AS with_doi,
                SUM(CASE WHEN embedding_source IN ('title_only','title_abstract') THEN 1 ELSE 0 END) AS indexed_text,
                SUM(CASE WHEN embedding_source='title_abstract' THEN 1 ELSE 0 END) AS indexed_title_abstract
                FROM papers GROUP BY conference,year ORDER BY conference,year"""
            )
        ]


def get_vector_index_status() -> list[dict[str, Any]]:
    with connect() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM vector_index_status ORDER BY conference, year")]


def update_vector_index_status(conference: str, year: int, indexed_count: int, embedding_source: str, status: str, error_message: str = "") -> None:
    with connect() as conn:
        conn.execute(
            """INSERT INTO vector_index_status(conference,year,indexed_count,embedding_source,status,error_message,built_at)
            VALUES(?,?,?,?,?,?,?)
            ON CONFLICT(conference,year) DO UPDATE SET
                indexed_count=excluded.indexed_count,
                embedding_source=excluded.embedding_source,
                status=excluded.status,
                error_message=excluded.error_message,
                built_at=excluded.built_at""",
            (conference, year, indexed_count, embedding_source, status, error_message, now_iso() if status == "built" else None),
        )


def cache_llm_result(cache_key: str, result_json: str, model_name: str) -> None:
    with connect() as conn:
        conn.execute(
            "INSERT INTO llm_cache(cache_key,result_json,model_name,created_at) VALUES(?,?,?,?) ON CONFLICT(cache_key) DO UPDATE SET result_json=excluded.result_json,model_name=excluded.model_name",
            (cache_key, result_json, model_name, now_iso()),
        )


def get_cached_llm_result(cache_key: str) -> str | None:
    with connect() as conn:
        row = conn.execute("SELECT result_json FROM llm_cache WHERE cache_key=?", (cache_key,)).fetchone()
        return row[0] if row else None


def get_papers_needing_enrichment(conferences: list[str] | None = None, years: list[int] | None = None, limit: int = 1000) -> list[dict[str, Any]]:
    sql = "SELECT * FROM papers WHERE abstract_status='missing'"
    args: list[Any] = []
    if conferences:
        sql += f" AND conference IN ({','.join('?' for _ in conferences)})"
        args.extend(conferences)
    if years:
        sql += f" AND year IN ({','.join('?' for _ in years)})"
        args.extend(years)
    sql += " ORDER BY conference, year DESC, title LIMIT ?"
    args.append(limit)
    with connect() as conn:
        return [_decode_paper(dict(r)) for r in conn.execute(sql, args)]


def save_run(state: dict[str, Any]) -> None:
    with connect() as conn:
        conn.execute(
            """INSERT INTO workflow_runs(id,config_version_id,state_json,created_at,updated_at)
            VALUES(?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET state_json=excluded.state_json,updated_at=excluded.updated_at""",
            (state["run_id"], state["config_version_id"], json_dumps(state), state["created_at"], now_iso()),
        )


def get_run(run_id: str) -> dict[str, Any]:
    with connect() as conn:
        row = conn.execute("SELECT state_json FROM workflow_runs WHERE id=?", (run_id,)).fetchone()
    if row is None:
        raise ValueError(f"Unknown run: {run_id}")
    return json.loads(row[0])
