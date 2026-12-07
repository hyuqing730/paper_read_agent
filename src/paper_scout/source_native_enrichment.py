from __future__ import annotations

import argparse
import html
import re
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any

import httpx
from bs4 import BeautifulSoup

from .config import CONTACT_EMAIL, DB_PATH, OPENALEX_API_KEY, USER_AGENT
from .database import update_paper_metadata
from .utils import extract_doi, now_iso, strip_tags


@dataclass(slots=True)
class NativeResult:
    paper_id: int
    provider: str
    abstract: str = ""
    doi: str = ""
    pdf_url: str = ""
    error: str = ""

    @property
    def useful(self) -> bool:
        return bool(self.abstract or self.doi or self.pdf_url)


def fast_get(url: str, **kwargs: Any) -> httpx.Response:
    headers = {"User-Agent": USER_AGENT, "Accept": "*/*"}
    headers.update(kwargs.pop("headers", {}) or {})
    response = httpx.get(url, headers=headers, timeout=15, follow_redirects=True, **kwargs)
    response.raise_for_status()
    return response


def clean_abstract(value: str) -> str:
    value = html.unescape(strip_tags(value or ""))
    value = re.sub(r"^\s*Abstract\s*", "", value, flags=re.I)
    return re.sub(r"\s+", " ", value).strip()


def _meta(soup: BeautifulSoup, *names: str) -> str:
    for name in names:
        node = soup.select_one(f"meta[name='{name}']") or soup.select_one(f"meta[property='{name}']")
        if node and node.get("content"):
            return html.unescape(node.get("content", "")).strip()
    return ""


def _abstract_after_heading(soup: BeautifulSoup) -> str:
    for section in soup.select("section.paper-section"):
        label = section.select_one(".section-label")
        if label and label.get_text(" ", strip=True).lower() == "abstract":
            candidates = [clean_abstract(node.get_text(" ", strip=True)) for node in section.find_all("p")]
            candidates = [candidate for candidate in candidates if candidate]
            if candidates:
                return max(candidates, key=len)
    for heading in soup.find_all(["h2", "h3", "h4", "strong"]):
        if heading.get_text(" ", strip=True).lower() == "abstract":
            node = heading.find_next(["p", "div"])
            if node:
                abstract = clean_abstract(node.get_text(" ", strip=True))
                if abstract:
                    return abstract
    node = soup.select_one("p.paper-abstract")
    if node:
        return clean_abstract(node.get_text(" ", strip=True))
    return ""


def parse_official_html(text: str) -> dict[str, str]:
    soup = BeautifulSoup(text or "", "lxml")
    abstract = _meta(soup, "citation_abstract", "dc.Description")
    if not abstract:
        for selector in (
            "section.item.abstract",
            "section.abstract",
            "div#abstract",
            "div.abstract",
            "p.abstract",
            ".abstract",
        ):
            node = soup.select_one(selector)
            if node:
                abstract = node.get_text(" ", strip=True)
                break
    if not abstract:
        abstract = _abstract_after_heading(soup)

    doi = _meta(soup, "citation_doi", "dc.Identifier")
    if doi.lower().startswith("doi:"):
        doi = doi[4:].strip()
    doi = extract_doi(doi) or extract_doi(text)
    pdf_url = _meta(soup, "citation_pdf_url")
    return {
        "abstract": clean_abstract(abstract),
        "doi": doi,
        "pdf_url": pdf_url,
    }


def _abstract_from_openalex_index(index: dict[str, Any]) -> str:
    words: list[tuple[int, str]] = []
    for word, positions in (index or {}).items():
        words.extend((int(pos), word) for pos in positions)
    return html.unescape(" ".join(word for _, word in sorted(words))).strip()


def fetch_official_detail(paper: dict[str, Any]) -> NativeResult:
    try:
        response = fast_get(paper["paper_url"])
        parsed = parse_official_html(response.text)
        return NativeResult(
            paper_id=paper["id"],
            provider="source_native_official",
            abstract=parsed["abstract"] if not paper.get("abstract") else "",
            doi=parsed["doi"] if not paper.get("doi") else "",
            pdf_url=parsed["pdf_url"] if not paper.get("pdf_url") else "",
        )
    except Exception as exc:
        return NativeResult(paper_id=paper["id"], provider="source_native_official", error=str(exc))


def fetch_openalex_by_doi(paper: dict[str, Any]) -> NativeResult:
    try:
        doi = str(paper.get("doi") or "").strip()
        if not doi:
            return NativeResult(paper_id=paper["id"], provider="openalex_doi", error="missing doi")
        params: dict[str, Any] = {}
        if OPENALEX_API_KEY:
            params["api_key"] = OPENALEX_API_KEY
        if CONTACT_EMAIL:
            params["mailto"] = CONTACT_EMAIL
        data = fast_get(f"https://api.openalex.org/works/doi:{doi}", params=params).json()
        abstract = _abstract_from_openalex_index(data.get("abstract_inverted_index") or {})
        best_oa = data.get("best_oa_location") or {}
        primary = data.get("primary_location") or {}
        return NativeResult(
            paper_id=paper["id"],
            provider="openalex_doi",
            abstract=abstract if not paper.get("abstract") else "",
            pdf_url=str(best_oa.get("pdf_url") or primary.get("pdf_url") or "") if not paper.get("pdf_url") else "",
        )
    except Exception as exc:
        return NativeResult(paper_id=paper["id"], provider="openalex_doi", error=str(exc))


def load_targets(
    years: list[int],
    conferences: list[str],
    limit: int | None = None,
    retry_not_found: bool = False,
) -> list[dict[str, Any]]:
    clauses = ["year IN (%s)" % ",".join("?" for _ in years)]
    args: list[Any] = list(years)
    if conferences:
        clauses.append("conference IN (%s)" % ",".join("?" for _ in conferences))
        args.extend(conferences)
    clauses.append("(TRIM(COALESCE(abstract,''))='' OR abstract_status='missing' OR TRIM(COALESCE(doi,''))='')")
    if not retry_not_found:
        clauses.append("COALESCE(enrichment_status,'')<>'not_found'")
    sql = f"""
        SELECT * FROM papers
        WHERE {' AND '.join(clauses)}
        ORDER BY conference, year, id
    """
    if limit:
        sql += " LIMIT ?"
        args.append(limit)
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(row) for row in conn.execute(sql, args)]


def choose_strategy(paper: dict[str, Any]) -> str:
    url = str(paper.get("paper_url") or "")
    source = str(paper.get("source_name") or "")
    has_abstract = bool(str(paper.get("abstract") or "").strip()) and paper.get("abstract_status") != "missing"
    if any(marker in url for marker in ("ojs.aaai.org", "proceedings.mlr.press", "papers.nips.cc", "proceedings.neurips.cc", "iclr.cc/virtual")):
        if ("iclr.cc/virtual" in url or "proceedings.mlr.press" in url or "papers.nips.cc" in url or "proceedings.neurips.cc" in url) and has_abstract:
            return ""
        return "official"
    if paper.get("doi") and "DBLP" in source:
        return "openalex_doi"
    return ""


def save_result(result: NativeResult) -> bool:
    values: dict[str, Any] = {
        "enrichment_status": "completed" if result.useful else "not_found",
        "enriched_at": now_iso(),
    }
    if result.error:
        values["enrichment_status"] = "failed"
        values["enrichment_error"] = result.error[:1000]
    if result.abstract:
        values["abstract"] = result.abstract
        values["abstract_status"] = "enriched"
        values["abstract_source"] = result.provider
    if result.doi:
        values["doi"] = result.doi
        values["doi_source"] = result.provider
    if result.pdf_url:
        values["pdf_url"] = result.pdf_url
        values["pdf_source"] = result.provider
    update_paper_metadata(result.paper_id, values)
    return result.useful


def enrich_native(
    targets: list[dict[str, Any]],
    workers: int = 8,
    dry_run: bool = False,
    max_seconds: float = 0,
) -> dict[str, int]:
    jobs = [(paper, choose_strategy(paper)) for paper in targets]
    jobs = [(paper, strategy) for paper, strategy in jobs if strategy]
    stats = {"targets": len(targets), "eligible": len(jobs), "processed": 0, "updated": 0, "not_found": 0, "failed": 0, "stopped_by_time": 0}
    fetchers = {
        "official": fetch_official_detail,
        "openalex_doi": fetch_openalex_by_doi,
    }
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        for start in range(0, len(jobs), max(1, workers)):
            if max_seconds and time.monotonic() - started >= max_seconds:
                stats["stopped_by_time"] = 1
                break
            chunk = jobs[start:start + max(1, workers)]
            futures = [executor.submit(fetchers[strategy], paper) for paper, strategy in chunk]
            for future in as_completed(futures):
                result = future.result()
                stats["processed"] += 1
                if result.error:
                    stats["failed"] += 1
                elif result.useful:
                    stats["updated"] += 1
                else:
                    stats["not_found"] += 1
                if not dry_run:
                    save_result(result)
            if stats["processed"] % 100 == 0 or stats["processed"] == len(jobs) or stats["stopped_by_time"]:
                print(f"processed={stats['processed']}/{len(jobs)} stats={stats}", flush=True)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast source-native abstract/DOI enrichment.")
    parser.add_argument("--years", default="2024,2025,2026")
    parser.add_argument("--conferences", default="AAAI,ICLR,ICML,KDD,NeurIPS,SIGIR,WWW")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-seconds", type=float, default=0)
    parser.add_argument("--retry-not-found", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    years = [int(x.strip()) for x in args.years.split(",") if x.strip()]
    conferences = [x.strip() for x in args.conferences.split(",") if x.strip()]
    targets = load_targets(years, conferences, args.limit or None, retry_not_found=args.retry_not_found)
    print(f"loaded targets={len(targets)} years={years} conferences={conferences}")
    print(enrich_native(targets, workers=args.workers, dry_run=args.dry_run, max_seconds=args.max_seconds))


if __name__ == "__main__":
    main()
