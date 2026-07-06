from __future__ import annotations

import html
import re
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

from bs4 import BeautifulSoup
from rapidfuzz.fuzz import ratio

from config import CONTACT_EMAIL, OPENALEX_API_KEY, SEMANTIC_SCHOLAR_API_KEY
from database import get_papers_needing_enrichment, log_enrichment, update_paper_metadata
from http_client import get
from utils import extract_doi, normalize_title, now_iso, strip_tags


@dataclass(slots=True)
class Enrichment:
    provider: str
    matched_title: str = ""
    abstract: str = ""
    doi: str = ""
    paper_url: str = ""
    pdf_url: str = ""

    @property
    def useful(self) -> bool:
        return any((self.abstract, self.doi, self.paper_url, self.pdf_url))


def _match_score(target: str, candidate: str) -> float:
    a, b = normalize_title(target), normalize_title(candidate)
    if not a or not b:
        return 0
    if a == b:
        return 100
    return ratio(a, b)


def _best_by_title(title: str, items: list[dict[str, Any]], title_getter):
    best = None
    best_score = 0.0
    for item in items:
        score = _match_score(title, title_getter(item))
        if score > best_score:
            best, best_score = item, score
    return best, best_score


class OfficialDetailProvider:
    name = "official_detail"

    def fetch(self, paper: dict[str, Any]) -> Enrichment:
        url = paper.get("paper_url", "")
        if not url:
            return Enrichment(self.name)
        response = get(url)
        content_type = response.headers.get("content-type", "")
        if "html" not in content_type and not response.text.lstrip().startswith("<"):
            return Enrichment(self.name)
        soup = BeautifulSoup(response.text, "lxml")

        def meta(*names: str) -> str:
            for name in names:
                node = soup.select_one(f"meta[name='{name}']") or soup.select_one(f"meta[property='{name}']")
                if node and node.get("content"):
                    return html.unescape(node.get("content", "")).strip()
            return ""

        matched_title = meta("citation_title", "og:title") or (soup.title.get_text(" ", strip=True) if soup.title else "")
        if matched_title and _match_score(paper["title"], matched_title) < 75:
            return Enrichment(self.name, matched_title=matched_title)
        abstract = meta("citation_abstract", "description", "og:description")
        if not abstract:
            node = soup.select_one("div.abstract") or soup.select_one("#abstract") or soup.find(attrs={"class": re.compile("abstract", re.I)})
            abstract = node.get_text(" ", strip=True) if node else ""
        pdf_url = meta("citation_pdf_url")
        doi = meta("citation_doi") or extract_doi(response.text)
        return Enrichment(self.name, matched_title, re.sub(r"^Abstract\s*", "", abstract, flags=re.I), doi, url, pdf_url)


class OpenAlexProvider:
    name = "openalex"

    def fetch(self, paper: dict[str, Any]) -> Enrichment:
        params: dict[str, Any] = {"search": paper["title"], "per-page": 5}
        if OPENALEX_API_KEY:
            params["api_key"] = OPENALEX_API_KEY
        if CONTACT_EMAIL:
            params["mailto"] = CONTACT_EMAIL
        results = get("https://api.openalex.org/works", params=params).json().get("results", [])
        best, score = _best_by_title(paper["title"], results, lambda x: x.get("display_name", ""))
        if not best or score < 88:
            return Enrichment(self.name, matched_title=best.get("display_name", "") if best else "")
        inverted = best.get("abstract_inverted_index") or {}
        words: list[tuple[int, str]] = []
        for word, positions in inverted.items():
            words.extend((int(pos), word) for pos in positions)
        abstract = " ".join(word for _, word in sorted(words))
        ids = best.get("ids") or {}
        oa = best.get("open_access") or {}
        primary = best.get("primary_location") or {}
        best_oa = best.get("best_oa_location") or {}
        return Enrichment(
            self.name,
            best.get("display_name", ""),
            html.unescape(abstract),
            str(ids.get("doi", "")).removeprefix("https://doi.org/"),
            str(primary.get("landing_page_url") or ids.get("openalex") or ""),
            str(best_oa.get("pdf_url") or primary.get("pdf_url") or oa.get("oa_url") or ""),
        )


class SemanticScholarProvider:
    name = "semantic_scholar"

    def fetch(self, paper: dict[str, Any]) -> Enrichment:
        headers = {"x-api-key": SEMANTIC_SCHOLAR_API_KEY} if SEMANTIC_SCHOLAR_API_KEY else {}
        params = {
            "query": paper["title"],
            "limit": 5,
            "fields": "title,abstract,externalIds,openAccessPdf,url,year,venue",
        }
        results = get("https://api.semanticscholar.org/graph/v1/paper/search", params=params, headers=headers).json().get("data", [])
        best, score = _best_by_title(paper["title"], results, lambda x: x.get("title", ""))
        if not best or score < 88:
            return Enrichment(self.name, matched_title=best.get("title", "") if best else "")
        external = best.get("externalIds") or {}
        pdf = best.get("openAccessPdf") or {}
        return Enrichment(
            self.name,
            best.get("title", ""),
            best.get("abstract") or "",
            external.get("DOI") or "",
            best.get("url") or "",
            pdf.get("url") or "",
        )


class CrossrefProvider:
    name = "crossref"

    def fetch(self, paper: dict[str, Any]) -> Enrichment:
        params = {
            "query.title": paper["title"],
            "rows": 5,
            "select": "DOI,title,abstract,URL,author,published",
        }
        if CONTACT_EMAIL:
            params["mailto"] = CONTACT_EMAIL
        items = get("https://api.crossref.org/works", params=params).json().get("message", {}).get("items", [])
        best, score = _best_by_title(paper["title"], items, lambda x: (x.get("title") or [""])[0])
        if not best or score < 90:
            return Enrichment(self.name, matched_title=(best.get("title") or [""])[0] if best else "")
        title = (best.get("title") or [""])[0]
        return Enrichment(
            self.name,
            title,
            strip_tags(best.get("abstract") or ""),
            best.get("DOI") or "",
            best.get("URL") or "",
            "",
        )


class ArxivProvider:
    name = "arxiv"

    def fetch(self, paper: dict[str, Any]) -> Enrichment:
        query = quote(f'ti:"{paper["title"]}"')
        response = get(f"https://export.arxiv.org/api/query?search_query={query}&start=0&max_results=5")
        soup = BeautifulSoup(response.text, "xml")
        entries = soup.find_all("entry")
        candidates = []
        for entry in entries:
            candidates.append({
                "title": entry.title.get_text(" ", strip=True) if entry.title else "",
                "summary": entry.summary.get_text(" ", strip=True) if entry.summary else "",
                "id": entry.id.get_text(strip=True) if entry.id else "",
                "pdf": next((link.get("href", "") for link in entry.find_all("link") if link.get("type") == "application/pdf"), ""),
                "doi": entry.find("arxiv:doi").get_text(strip=True) if entry.find("arxiv:doi") else "",
            })
        best, score = _best_by_title(paper["title"], candidates, lambda x: x["title"])
        if not best or score < 88:
            return Enrichment(self.name, matched_title=best["title"] if best else "")
        return Enrichment(self.name, best["title"], best["summary"], best["doi"], best["id"], best["pdf"])


PROVIDERS = [OfficialDetailProvider(), OpenAlexProvider(), SemanticScholarProvider(), CrossrefProvider(), ArxivProvider()]
PROVIDER_MODES = {
    "fast": [OpenAlexProvider(), CrossrefProvider()],
    "balanced": [OpenAlexProvider(), SemanticScholarProvider(), CrossrefProvider()],
    "full": PROVIDERS,
}


def providers_for_mode(mode: str):
    return PROVIDER_MODES.get(mode, PROVIDER_MODES["fast"])


def provider_names_for_mode(mode: str) -> list[str]:
    return [provider.name for provider in providers_for_mode(mode)]


def enrich_paper(
    paper: dict[str, Any],
    *,
    providers=None,
    stop_when_abstract_found: bool = True,
) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    abstract_found = bool((paper.get("abstract") or "").strip())

    for provider in providers or PROVIDER_MODES["fast"]:
        try:
            result = provider.fetch({**paper, **merged})
            if result.useful:
                for field in ("abstract", "doi", "paper_url", "pdf_url"):
                    value = getattr(result, field)
                    if value and not merged.get(field) and not paper.get(field):
                        merged[field] = value
                        if field == "abstract":
                            merged["abstract_source"] = provider.name
                        elif field == "doi":
                            merged["doi_source"] = provider.name
                        elif field == "pdf_url":
                            merged["pdf_source"] = provider.name
                log_enrichment(paper["id"], provider.name, "matched", matched_title=result.matched_title)
            else:
                log_enrichment(paper["id"], provider.name, "not_found", matched_title=result.matched_title)
            if stop_when_abstract_found and (merged.get("abstract") or abstract_found):
                break
        except Exception as exc:
            log_enrichment(paper["id"], provider.name, "failed", str(exc))
        time.sleep(0.08)

    if merged:
        # Determine abstract_status
        final_abstract = merged.get("abstract") or paper.get("abstract") or ""
        merged["abstract_status"] = "original" if paper.get("abstract", "").strip() else ("enriched" if merged.get("abstract") else "missing")
        merged["enrichment_status"] = "completed"
        merged["enriched_at"] = now_iso()
        merged["enrichment_error"] = ""
        update_paper_metadata(paper["id"], merged)

    return merged


def enrich_batch(
    papers: list[dict[str, Any]],
    progress=None,
    limit: int | None = None,
    mode: str = "fast",
    stop_when_abstract_found: bool = True,
) -> dict[str, int]:
    targets = papers[:limit] if limit else papers
    providers = providers_for_mode(mode)
    stats = {
        "total": len(targets),
        "updated": 0,
        "unchanged": 0,
        "failed": 0,
        "mode": mode if mode in PROVIDER_MODES else "fast",
        "providers": ",".join(provider.name for provider in providers),
    }
    for index, paper in enumerate(targets, 1):
        try:
            result = enrich_paper(
                paper,
                providers=providers,
                stop_when_abstract_found=stop_when_abstract_found,
            )
            stats["updated" if result else "unchanged"] += 1
        except Exception:
            stats["failed"] += 1
        if progress:
            progress(index, len(targets), stats)
    return stats
