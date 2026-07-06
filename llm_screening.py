from __future__ import annotations

import hashlib
import json
import re
import time
from typing import Any

from config import (
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MAX_ABSTRACT_CHARS,
    LLM_MAX_RETRIES,
    LLM_MODEL,
    LLM_TIMEOUT_SECONDS,
)
from database import (
    cache_llm_result,
    get_cached_llm_result,
    has_cached_abstract_screening,
    save_abstract_screening,
)
from models import AbstractScreenResult
from utils import compact_text, split_terms


class LLMNotConfigured(RuntimeError):
    pass


def configured() -> bool:
    return bool(LLM_API_KEY and LLM_MODEL and LLM_BASE_URL)


def client():
    if not configured():
        raise LLMNotConfigured("请在 .env 中配置 LLM_BASE_URL、LLM_API_KEY 和 LLM_MODEL。")
    from openai import OpenAI
    return OpenAI(
        api_key=LLM_API_KEY,
        base_url=LLM_BASE_URL,
        timeout=LLM_TIMEOUT_SECONDS,
        max_retries=LLM_MAX_RETRIES,
    )


def _extract_json(text: str) -> dict[str, Any]:
    text = (text or "").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S | re.I)
        if fenced:
            return json.loads(fenced.group(1))
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            raise ValueError("模型输出中没有 JSON 对象")
        return json.loads(match.group(0))


def _call(system: str, payload: dict[str, Any]) -> dict[str, Any]:
    response = client().chat.completions.create(
        model=LLM_MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
    )
    return _extract_json(response.choices[0].message.content or "")


def _make_cache_key(screen_type: str, record_id: int, config_hash: str, text_hash: str) -> str:
    raw = f"{screen_type}:{record_id}:{config_hash}:{text_hash}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:40]


# ---------------------------------------------------------------------------
# Abstract screening
# ---------------------------------------------------------------------------

def abstract_screen_one(record: dict[str, Any], config: dict[str, Any]) -> AbstractScreenResult:
    abstract = (record.get("abstract") or "").strip()
    if not abstract:
        raise ValueError("摘要缺失保护：该论文不得调用摘要级 LLM")

    payload = {
        "project": {
            "research_goal": config.get("research_goal", ""),
            "include_criteria": split_terms(config.get("include_criteria", "")),
            "exclude_criteria": split_terms(config.get("exclude_criteria", "")),
            "required_keywords": split_terms(config.get("required_keywords", "")),
            "optional_keywords": split_terms(config.get("optional_keywords", "")),
            "negative_keywords": split_terms(config.get("negative_keywords", "")),
            "method_taxonomy": config.get("method_taxonomy", ""),
        },
        "paper": {
            "conference": record.get("conference"),
            "year": record.get("year"),
            "title": record.get("title"),
            "abstract": compact_text(abstract, LLM_MAX_ABSTRACT_CHARS),
        },
    }
    system = """You are a title-and-abstract academic paper screener. Judge only from the supplied title and abstract.
Hard rules:
1. Do not infer a method that is not explicitly stated in the title or abstract.
2. This workflow does not use PDFs or full text. Do not request full-text verification.
3. Mark "纳入候选" only when title/abstract clearly match the research goal and at least one target task or method family.
4. Mark "可能相关" when the topic is relevant but the method, task, dataset, or social-media setting is not fully clear from title/abstract.
5. Mark "排除候选" only when title/abstract are clearly unrelated to the research goal or clearly outside the target scope.
6. Absence of a method in the abstract is uncertainty, not proof that the paper is irrelevant.
Additional project instruction: {PROJECT_INSTRUCTION}
Return JSON only, with Chinese explanations:
{
  "abstract_screen_decision": "纳入候选|可能相关|排除候选",
  "relevance_score": 0-5,
  "confidence": 0-1,
  "topic_match": 0-5 integer,
  "method_clarity": 0-5 integer,
  "matched_criteria": [string],
  "missing_information": [string],
  "screening_reason": string,
  "next_check": "manual_review|none"
}"""
    system = system.replace("{PROJECT_INSTRUCTION}", config.get("screening_prompt", ""))
    return AbstractScreenResult.model_validate(_call(system, payload))


def _abstract_text_hash(record: dict[str, Any], config: dict[str, Any]) -> str:
    """Compute a hash of the abstract + config to detect changes for caching."""
    text = (record.get("abstract") or "").strip()[:200]
    config_sig = str(config.get("config_hash", ""))[:16]
    raw = f"{text}:{config_sig}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def batch_abstract_screen(
    records: list[dict[str, Any]],
    config: dict[str, Any],
    progress=None,
    force: bool = False,
) -> dict[str, int]:
    config_hash = config.get("config_hash", "")
    stats = {
        "total": len(records),
        "success": 0,
        "skipped_missing_abstract": 0,
        "cached": 0,
        "failed": 0,
    }

    for index, record in enumerate(records, 1):
        rid = record["id"]

        # Skip missing abstract papers
        if not (record.get("abstract") or "").strip():
            stats["skipped_missing_abstract"] += 1
            if progress:
                progress(index, len(records), stats)
            continue

        # Check cache
        cached_decision = has_cached_abstract_screening(rid)
        text_hash = _abstract_text_hash(record, config)
        cache_key = _make_cache_key("abstract", rid, config_hash, text_hash)
        cached_result = get_cached_llm_result(cache_key)

        if not force and cached_result:
            try:
                result = json.loads(cached_result)
                save_abstract_screening(rid, result, LLM_MODEL)
                stats["cached"] += 1
                if progress:
                    progress(index, len(records), stats)
                continue
            except Exception:
                pass

        if not force and cached_decision:
            stats["cached"] += 1
            if progress:
                progress(index, len(records), stats)
            continue

        # Call LLM
        try:
            result = abstract_screen_one(record, config).model_dump()
            save_abstract_screening(rid, result, LLM_MODEL)
            # Cache the result
            cache_llm_result(cache_key, json.dumps(result, ensure_ascii=False), LLM_MODEL)
            stats["success"] += 1
        except Exception as exc:
            fallback = {
                "abstract_screen_decision": "可能相关",
                "relevance_score": 0,
                "confidence": 0,
                "topic_match": 0,
                "method_clarity": 0,
                "matched_criteria": [],
                "missing_information": ["模型调用失败"],
                "screening_reason": "模型调用失败，保留为可能相关候选，等待人工确认。",
                "next_check": "manual_review",
            }
            try:
                save_abstract_screening(rid, fallback, LLM_MODEL, str(exc))
            except ValueError:
                pass
            stats["failed"] += 1

        if progress:
            progress(index, len(records), stats)
        time.sleep(0.03)

    return stats
