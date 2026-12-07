from __future__ import annotations

import csv
import io
import json
import zipfile
from typing import Any

from .database import list_screening_records
from .decisions import effective_decision

BASE_COLUMNS = ["id", "paper_id", "conference", "year", "title", "abstract", "paper_url", "doi",
                "effective_decision", "screening_status", "abstract_screen_decision", "abstract_reason",
                "abstract_error", "manual_decision", "manual_reason", "screening_evidence",
                "screening_provenance", "screening_fingerprint"]


def csv_bytes(rows: list[dict[str, Any]]) -> bytes:
    columns = list(dict.fromkeys([*BASE_COLUMNS, *(key for row in rows for key in row)]))
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=columns)
    writer.writeheader()
    for row in rows:
        writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
                         for key, value in row.items()})
    return buffer.getvalue().encode("utf-8-sig")


def build_export_tables(config_version_id: int, paper_ids: list[int] | None = None) -> dict[str, list[dict[str, Any]]]:
    rows = [{**row, "effective_decision": effective_decision(row)} for row in list_screening_records(config_version_id)]
    if paper_ids is not None:
        allowed = set(paper_ids)
        rows = [r for r in rows if r["paper_id"] in allowed]
    return {
        "01_candidates_high_recall.csv": rows,
        "02_screening_needed.csv": [r for r in rows if r["effective_decision"] in {"pending", "failed", "missing_abstract"}],
        "03_final_title_abstract_candidates.csv": [r for r in rows if r["effective_decision"] in {"included", "uncertain"}],
        "04_decisions_and_exclusions.csv": [r for r in rows if r["effective_decision"] == "excluded" or r.get("manual_decision")],
    }


def build_export_zip(config_version_id: int, paper_ids: list[int] | None = None) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, rows in build_export_tables(config_version_id, paper_ids).items():
            archive.writestr(name, csv_bytes(rows))
        archive.writestr("README.txt", "01=完整粗检索记录；02=待筛选/缺摘要/失败；03=有效纳入或可能相关；04=排除及人工判断审计。\n"
                         "各表用途不同，允许跨表重复；03 中人工排除优先于模型判断。仅依据标题摘要，不代表全文核验。\n")
    return buffer.getvalue()
