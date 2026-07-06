from __future__ import annotations

import io
import zipfile
from typing import Any

import pandas as pd

from database import list_screening_records


def csv_bytes(rows: list[dict[str, Any]]) -> bytes:
    if not rows:
        return b""
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig")


def build_export_tables(config_version_id: int) -> dict[str, list[dict[str, Any]]]:
    rows = list_screening_records(config_version_id)

    # Table 1: High-recall candidates (semantic + BM25 + keyword)
    high_recall = [
        r
        for r in rows
        if r.get("prefilter_decision") in {"PREFILTER_INCLUDED", "PREFILTER_PENDING", "PREFILTER_EXCLUDED_CANDIDATE"}
        and not r.get("final_decision")
    ]

    # Table 2: Papers that still need abstracts or MiMo title-abstract screening
    screening_needed = [
        r
        for r in rows
        if r.get("abstract_screen_decision") == "待补摘要"
        or r.get("next_check") in {"abstract_missing", "abstract_screening"}
        or r.get("abstract_status") == "missing"
        or not r.get("abstract_screen_decision")
    ]

    # Table 3: Final candidates from title/abstract screening
    final_candidates = [
        r
        for r in rows
        if r.get("abstract_screen_decision") in {"纳入候选", "可能相关"}
        or r.get("final_decision") == "最终纳入"
        or r.get("manual_decision") == "最终纳入"
    ]

    # Table 4: Excluded or manually pending records
    decisions = [
        r
        for r in rows
        if r.get("abstract_screen_decision") == "排除候选"
        or r.get("final_decision")
        or r.get("manual_decision")
    ]

    return {
        "01_candidates_high_recall.csv": high_recall,
        "02_screening_needed.csv": screening_needed,
        "03_final_title_abstract_candidates.csv": final_candidates,
        "04_decisions_and_exclusions.csv": decisions,
    }


def build_export_zip(config_version_id: int) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        tables = build_export_tables(config_version_id)
        for name, rows in tables.items():
            archive.writestr(name, csv_bytes(rows))
        archive.writestr(
            "README.txt",
            "01=高召回候选（语义/BM25/关键词粗检索）；\n"
            "02=仍需摘要补全或 MiMo 标题摘要筛选的论文；\n"
            "03=标题摘要筛选后的最终候选论文；\n"
            "04=排除候选和人工最终结论记录。\n",
        )
    return buffer.getvalue()
