from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any

try:
    from rank_bm25 import BM25Okapi
except ImportError:
    class BM25Okapi:
        def __init__(self, corpus):
            self.corpus = corpus
            self.n = len(corpus)
            self.avgdl = sum(len(d) for d in corpus) / max(self.n, 1)
            self.df = defaultdict(int)
            for doc in corpus:
                for token in set(doc):
                    self.df[token] += 1

        def get_scores(self, query):
            scores = []
            k1, b = 1.5, 0.75
            for doc in self.corpus:
                tf = defaultdict(int)
                for token in doc:
                    tf[token] += 1
                score = 0.0
                for token in query:
                    freq = tf[token]
                    if not freq:
                        continue
                    n_q = self.df.get(token, 0)
                    idf = math.log(1 + (self.n - n_q + 0.5) / (n_q + 0.5))
                    denom = freq + k1 * (1 - b + b * len(doc) / max(self.avgdl, 1e-9))
                    score += idf * (freq * (k1 + 1)) / denom
                scores.append(score)
            return scores

from .database import upsert_prefilter_record
from .utils import normalize_title, split_terms

TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9+_.-]*|[\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    return [x.lower() for x in TOKEN_RE.findall(text or "")]


def parse_taxonomy(value: str) -> dict[str, list[str]]:
    output: dict[str, list[str]] = {}
    for line in (value or "").splitlines():
        line = line.strip()
        if not line:
            continue
        if ":" in line or "：" in line:
            canonical, rest = re.split(r"[:：]", line, maxsplit=1)
            terms = split_terms(rest)
            output[canonical.strip()] = [canonical.strip(), *terms]
        else:
            output[line] = [line]
    return output


def _contains(text: str, term: str) -> bool:
    return normalize_title(term) in normalize_title(text)


def high_recall_prefilter(
    papers: list[dict[str, Any]],
    config: dict[str, Any],
    semantic_results: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Combined semantic + BM25 + keyword recall prefilter.

    Args:
        papers: list of paper dicts from the database.
        config: screening config version dict.
        semantic_results: optional pre-computed semantic search results
            (list of dicts with paper_id and semantic_score).

    Returns:
        List of dicts with scores and decisions.
    """
    if not papers:
        return []

    required = split_terms(config.get("required_keywords", ""))
    optional = split_terms(config.get("optional_keywords", ""))
    negative = split_terms(config.get("negative_keywords", ""))
    synonyms = split_terms(config.get("synonyms", ""))
    taxonomy = parse_taxonomy(config.get("method_taxonomy", ""))
    include_no_abstract = bool(config.get("include_no_abstract", True))
    top_k = int(config.get("top_k", 500))
    prefilter_limit = int(config.get("prefilter_limit", top_k))

    # Build synonym->canonical map
    synonym_to_canonical: dict[str, str] = {}
    for canonical, syns in taxonomy.items():
        for synonym in syns:
            synonym_to_canonical[synonym] = canonical
    for syn in synonyms:
        if syn not in synonym_to_canonical:
            synonym_to_canonical[syn] = syn

    # Build semantic score lookup
    semantic_lookup: dict[int, float] = {}
    if semantic_results:
        for r in semantic_results:
            semantic_lookup[r["paper_id"]] = r["semantic_score"]

    # Prepare BM25
    documents = [f"{p.get('title','')} {p.get('abstract','')}" for p in papers]
    tokenized = [tokenize(doc) or ["__empty__"] for doc in documents]
    bm25 = BM25Okapi(tokenized)
    query_terms = [*required, *optional, *synonym_to_canonical.keys(), *synonyms]
    query = tokenize(" ".join([config.get("research_goal", ""), *query_terms])) or ["paper"]
    raw_scores = bm25.get_scores(query)
    # Handle both list and numpy array
    if hasattr(raw_scores, 'shape'):
        max_bm25 = float(raw_scores.max()) if raw_scores.size > 0 else 0
    else:
        max_bm25 = max(raw_scores) if raw_scores else 0

    rows: list[dict[str, Any]] = []
    for paper, text, raw in zip(papers, documents, raw_scores):
        has_abstract = bool((paper.get("abstract") or "").strip())

        pid = paper["id"]

        # Semantic score
        semantic_score = semantic_lookup.get(pid, 0.0)

        # Keyword matching
        matched_required = [term for term in required if _contains(text, term)]
        matched_optional = [term for term in optional if _contains(text, term)]
        matched_negative = [term for term in negative if _contains(text, term)]
        matched_synonyms = [term for term in synonym_to_canonical if _contains(text, term)]
        canonical_matches = sorted({synonym_to_canonical[x] for x in matched_synonyms})

        # BM25 normalized score
        bm25_score = float(raw / max_bm25) if max_bm25 > 0 else 0.0

        # Keyword score
        keyword_score = 3.0 * len(matched_required) + 1.5 * len(matched_optional) + 1.25 * len(canonical_matches)
        negative_penalty = min(2.5, 0.75 * len(matched_negative))

        # Combined recall score (weighted)
        w_semantic = 4.0
        w_bm25 = 3.0
        w_keyword = 2.0
        combined_recall_score = (
            w_semantic * semantic_score
            + w_bm25 * bm25_score
            + w_keyword * (keyword_score / max(keyword_score, 1))
        ) / (w_semantic + w_bm25 + w_keyword) - negative_penalty / 10.0

        prefilter_score = combined_recall_score

        # Decision logic
        has_positive = bool(matched_required or matched_optional or canonical_matches)
        if has_positive or bm25_score >= 0.35 or semantic_score >= 0.5:
            prefilter_decision = "PREFILTER_INCLUDED"
            title_decision = "纳入候选"
        elif matched_negative and not has_positive and bm25_score < 0.15 and semantic_score < 0.3:
            prefilter_decision = "PREFILTER_EXCLUDED_CANDIDATE"
            title_decision = "排除候选"
        else:
            prefilter_decision = "PREFILTER_PENDING"
            title_decision = "待定"

        if not has_abstract and not include_no_abstract:
            prefilter_decision = "PREFILTER_MISSING_ABSTRACT"
            title_decision = "待定"
        next_check = "abstract_screening" if has_abstract else "abstract_missing"

        rows.append({
            **paper,
            "semantic_score": round(semantic_score, 6),
            "bm25_score": round(bm25_score, 6),
            "keyword_score": round(keyword_score, 6),
            "combined_recall_score": round(combined_recall_score, 6),
            "prefilter_score": round(prefilter_score, 6),
            "matched_keywords": matched_required + matched_optional,
            "matched_synonyms": matched_synonyms,
            "matched_taxonomy": canonical_matches,
            "negative_matches": matched_negative,
            "prefilter_decision": prefilter_decision,
            "title_screen_decision": title_decision,
            "abstract_screen_decision": "待补摘要" if not has_abstract else "",
            "next_check": next_check,
        })

    rows.sort(key=lambda x: (-x["combined_recall_score"], -int(x.get("year", 0)), x.get("title", "")))

    # Apply limit but keep all keyword-matched papers
    limited = []
    seen_ids = set()
    for row in rows:
        if len(limited) >= prefilter_limit and row["prefilter_decision"] != "PREFILTER_INCLUDED" and row.get("abstract", "").strip():
            continue
        if row["id"] not in seen_ids:
            limited.append(row)
            seen_ids.add(row["id"])

    return limited


def save_prefilter_results(config: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    for row in rows:
        upsert_prefilter_record(config, row, row)
