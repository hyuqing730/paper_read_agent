"""One decision precedence for UI, CLI and exports."""
from typing import Any


def effective_decision(record: dict[str, Any]) -> str:
    manual = record.get("manual_decision") or record.get("final_decision")
    if manual:
        return {"最终纳入": "included", "最终排除": "excluded", "人工待定": "pending"}.get(manual, "pending")
    if record.get("abstract_error") or record.get("screening_status") == "failed":
        return "failed"
    if not (record.get("abstract") or "").strip():
        return "missing_abstract"
    if record.get("screening_status") != "success":
        return "pending"
    return {"纳入候选": "included", "可能相关": "uncertain", "排除候选": "excluded"}.get(
        record.get("abstract_screen_decision"), "pending")


def decision_groups(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    groups = {key: [] for key in ("included", "uncertain", "excluded", "pending", "failed", "missing_abstract")}
    for record in records:
        groups[effective_decision(record)].append(record)
    return groups
