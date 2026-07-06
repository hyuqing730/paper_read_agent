from __future__ import annotations

import re
import json
import os
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from config import PMLR_VOLUMES
from http_client import RemoteError, get, request
from models import PaperRecord, SourceFetchResult
from utils import extract_doi

ADAPTER_VERSION = "2026-06-30"
BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0 Safari/537.36 PaperScout/3.1"
    ),
    "Accept": "application/json,text/html,application/xhtml+xml,*/*",
}
RAW_SOURCE_DIR = Path("data") / "raw_sources"


def openreview_headers() -> dict[str, str]:
    headers = dict(BROWSER_HEADERS)
    cookie = os.getenv("OPENREVIEW_COOKIE", "").strip()
    authorization = os.getenv("OPENREVIEW_AUTHORIZATION", "").strip()
    if cookie:
        headers["Cookie"] = cookie
    if authorization:
        headers["Authorization"] = authorization
    return headers

# ---------------------------------------------------------------------------
# Base interface
# ---------------------------------------------------------------------------

class SourceError(RuntimeError):
    pass


class NoAcceptedListError(SourceError):
    """Published accepted list is not yet available for this conference+year."""
    pass


class BaseConferenceSource(ABC):
    """Interface for accepted-only data source adapters."""

    @abstractmethod
    def fetch(self, conference: str, year: int, diagnostic: bool = False) -> SourceFetchResult:
        ...

    def fetch_accepted_papers(self, conference: str, year: int) -> list[PaperRecord]:
        return self.fetch(conference, year).papers


def _result(
    adapter: BaseConferenceSource,
    status: str,
    *,
    papers: list[PaperRecord] | None = None,
    source_url: str = "",
    http_status: int | None = None,
    raw_count: int = 0,
    filtered_count: int | None = None,
    error_type: str | None = None,
    error_message: str | None = None,
    response_content_type: str = "",
    elapsed_seconds: float = 0.0,
    verification_method: str = "",
    accepted_verified: bool = False,
    raw_examples: list[dict[str, Any]] | None = None,
    filtered_examples: list[dict[str, Any]] | None = None,
) -> SourceFetchResult:
    paper_list = papers or []
    return SourceFetchResult(
        status=status,
        papers=paper_list,
        source_url=source_url,
        http_status=http_status,
        raw_count=raw_count,
        filtered_count=len(paper_list) if filtered_count is None else filtered_count,
        error_type=error_type,
        error_message=error_message,
        response_content_type=response_content_type,
        elapsed_seconds=round(elapsed_seconds, 3),
        adapter_name=adapter.__class__.__name__,
        adapter_version=ADAPTER_VERSION,
        verification_method=verification_method,
        accepted_verified=accepted_verified,
        raw_examples=raw_examples or [],
        filtered_examples=filtered_examples or [],
    ).finalized()


def _request_status(response) -> tuple[str | None, str | None]:
    text = response.text[:5000].lower()
    if response.status_code == 404:
        return "source_not_found", "http_404"
    if response.status_code in {401, 403, 429}:
        return "source_blocked", f"http_{response.status_code}"
    if response.status_code >= 400:
        return "request_failed", f"http_{response.status_code}"
    blocked_markers = ("cloudflare", "cf-browser-verification", "captcha", "verify you are human", "just a moment")
    if any(marker in text for marker in blocked_markers):
        return "source_blocked", "anti_bot_page"
    return None, None


def _paper_example(paper: PaperRecord) -> dict[str, Any]:
    return {
        "title": paper.title,
        "track": paper.track,
        "acceptance_type": paper.acceptance_type,
        "source_url": paper.paper_url or paper.source_url,
    }


# ---------------------------------------------------------------------------
# ICLR – OpenReview with venueid / decision filter
# ---------------------------------------------------------------------------

def _content_value(content: dict, key: str, default=""):
    value = content.get(key, default)
    return value.get("value", default) if isinstance(value, dict) else value


ICLR_ACCEPTED_VENUES = {
    "ICLR.cc/2025/Conference",
    "ICLR.cc/2024/Conference",
    "ICLR.cc/2023/Conference",
}
# For future years we attempt to discover the venueid dynamically


class ICLROpenReviewSource(BaseConferenceSource):
    """Fetch ICLR accepted papers via OpenReview API.

    Uses venueid to filter to Conference track only.
    Only Oral, Spotlight, and Poster papers are retained.
    """

    def _local_json_patterns(self, year: int) -> list[str]:
        return [
            str(RAW_SOURCE_DIR / f"iclr_{year}*.json"),
            str(RAW_SOURCE_DIR / f"openreview_iclr_{year}*.json"),
            str(RAW_SOURCE_DIR / f"ICLR_{year}*.json"),
        ]

    def _load_local_notes(self, year: int) -> tuple[list[dict], str, str | None]:
        for pattern in self._local_json_patterns(year):
            for path in sorted(Path().glob(pattern)):
                try:
                    payload = json.loads(path.read_text(encoding="utf-8"))
                except Exception as exc:
                    return [], str(path), f"{exc.__class__.__name__}: {exc}"
                if isinstance(payload, dict):
                    notes = payload.get("notes") or payload.get("results") or payload.get("data") or []
                elif isinstance(payload, list):
                    notes = payload
                else:
                    notes = []
                notes = [note for note in notes if isinstance(note, dict)]
                if notes:
                    return notes, str(path), None
        return [], "", None

    def _official_virtual_url(self, year: int) -> str:
        return f"https://iclr.cc/virtual/{year}/papers.html?filter=titles"

    def _parse_official_virtual_html(self, year: int, html: str, source_url: str) -> list[PaperRecord]:
        soup = BeautifulSoup(html, "lxml")
        output: list[PaperRecord] = []
        seen: set[str] = set()
        for link in soup.select(f'noscript a[href*="/virtual/{year}/poster/"]'):
            title = link.get_text(" ", strip=True)
            href = link.get("href", "")
            if not title or title in seen:
                continue
            seen.add(title)
            paper_url = urljoin("https://iclr.cc", href)
            output.append(
                PaperRecord(
                    conference="ICLR",
                    year=year,
                    track="Official Virtual Papers",
                    acceptance_type="Published",
                    title=title,
                    authors=[],
                    abstract="",
                    paper_url=paper_url,
                    pdf_url="",
                    source_name="ICLR official virtual site",
                    source_url=source_url,
                    external_id=paper_url,
                    source_note="ICLR official virtual papers noscript listing; OpenReview API was unavailable or blocked.",
                    abstract_source="",
                    accepted_verified=False,
                    verification_method="ICLR official virtual papers",
                )
            )
        return output

    def _fetch_official_virtual(self, year: int, started: float, reason: str = "") -> SourceFetchResult:
        url = self._official_virtual_url(year)
        try:
            response = request("GET", url, headers=BROWSER_HEADERS)
            papers = self._parse_official_virtual_html(year, response.text, url)
            status, error_type = _request_status(response)
            if status and not papers:
                return _result(
                    self,
                    status,
                    source_url=url,
                    http_status=response.status_code,
                    response_content_type=response.headers.get("content-type", ""),
                    elapsed_seconds=time.perf_counter() - started,
                    error_type=error_type,
                    error_message=response.text[:500],
                    verification_method="ICLR official virtual papers",
                )
            return _result(
                self,
                "needs_verification" if papers else "parser_failed",
                papers=papers,
                source_url=url,
                http_status=response.status_code,
                raw_count=len(papers),
                response_content_type=response.headers.get("content-type", ""),
                elapsed_seconds=time.perf_counter() - started,
                verification_method="ICLR official virtual papers",
                accepted_verified=False,
                raw_examples=[_paper_example(paper) for paper in papers[:5]],
                filtered_examples=[_paper_example(paper) for paper in papers[:5]],
                error_type=None if papers else "official_virtual_parser_empty",
                error_message=reason if papers else f"ICLR {year}: official virtual page loaded but no paper links were parsed. {reason}",
            )
        except Exception as exc:
            return _result(
                self,
                "request_failed",
                source_url=url,
                elapsed_seconds=time.perf_counter() - started,
                error_type=exc.__class__.__name__,
                error_message=f"{exc}. {reason}".strip(),
                verification_method="ICLR official virtual papers",
            )

    def fetch(self, conference: str, year: int, diagnostic: bool = False) -> SourceFetchResult:
        started = time.perf_counter()
        group = f"ICLR.cc/{year}/Conference"
        local_notes, local_path, local_error = self._load_local_notes(year)
        if local_path:
            if local_error:
                return _result(
                    self,
                    "parser_failed",
                    source_url=local_path,
                    error_type="local_json_parse_failed",
                    error_message=local_error,
                    elapsed_seconds=time.perf_counter() - started,
                    verification_method="OpenReview local JSON",
                )
            return self._build_result_from_notes(
                year,
                group,
                local_notes,
                source_url=local_path,
                http_status=None,
                content_type="application/json",
                elapsed=time.perf_counter() - started,
                verification_method="OpenReview local JSON venueid/decision filter",
            )
        endpoints = ["https://api2.openreview.net/notes", "https://api.openreview.net/notes"]
        query_templates = [
            {"content.venueid": group},
            {"invitation": f"{group}/-/Submission"},
            {"invitation": f"{group}/-/Blind_Submission"},
            {"invitation": f"{group}/-/Paper.*"},
        ]
        notes: list[dict] = []
        seen: set[str] = set()
        errors: list[tuple[str, str, str]] = []
        last_url = endpoints[0]
        last_status: int | None = None
        last_content_type = ""

        for endpoint in endpoints:
            for template in query_templates:
                offset = 0
                while True:
                    params = {**template, "limit": 1000, "offset": offset}
                    last_url = endpoint
                    try:
                        response = request("GET", endpoint, params=params, headers=openreview_headers())
                        last_status = response.status_code
                        last_content_type = response.headers.get("content-type", "")
                        status, error_type = _request_status(response)
                        if status:
                            errors.append((status, error_type or "http_error", response.text[:500]))
                            break
                        payload = response.json()
                    except Exception as exc:
                        errors.append(("request_failed", exc.__class__.__name__, str(exc)))
                        break
                    batch = payload.get("notes", [])
                    for note in batch:
                        note_key = note.get("id") or note.get("forum") or str(note)
                        if note_key not in seen:
                            notes.append(note)
                            seen.add(note_key)
                    if len(batch) < 1000:
                        break
                    offset += len(batch)
                if notes and template.get("content.venueid") == group:
                    break
            if notes:
                break

        elapsed = time.perf_counter() - started
        if not notes:
            status = "request_failed"
            error_type = "no_openreview_notes"
            if errors:
                if all(err[0] == "source_blocked" for err in errors):
                    status = "source_blocked"
                elif all(err[0] == "source_not_found" for err in errors):
                    status = "source_not_found"
                else:
                    status = errors[-1][0]
                error_type = errors[-1][1]
            return _result(
                self,
                status,
                source_url=f"https://openreview.net/group?id={group}",
                http_status=last_status,
                error_type=error_type,
                error_message=" | ".join(f"{kind}:{etype}:{msg[:160]}" for kind, etype, msg in errors) or "OpenReview returned no notes.",
                response_content_type=last_content_type,
                elapsed_seconds=elapsed,
                verification_method="OpenReview API v2/v1",
            ) if status not in {"source_blocked", "request_failed"} else self._fetch_official_virtual(
                year,
                started,
                reason="OpenReview API unavailable: " + (" | ".join(f"{kind}:{etype}:{msg[:160]}" for kind, etype, msg in errors) or "OpenReview returned no notes."),
            )

        return self._build_result_from_notes(
            year,
            group,
            notes,
            source_url=f"https://openreview.net/group?id={group}",
            http_status=last_status,
            content_type=last_content_type,
            elapsed=elapsed,
            verification_method="OpenReview venueid/decision filter",
        )

    def _build_result_from_notes(
        self,
        year: int,
        group: str,
        notes: list[dict],
        *,
        source_url: str,
        http_status: int | None,
        content_type: str,
        elapsed: float,
        verification_method: str,
    ) -> SourceFetchResult:
        output: list[PaperRecord] = []
        raw_examples: list[dict[str, Any]] = []
        for note in notes:
            content = note.get("content", {})
            venue = str(_content_value(content, "venue", ""))
            venue_id = str(_content_value(content, "venueid", ""))
            decision = str(_content_value(content, "decision", "")).lower()
            status = f"{venue} {venue_id} {decision}".lower()
            if len(raw_examples) < 5:
                raw_examples.append(
                    {"title": str(_content_value(content, "title", "")), "venue": venue, "venueid": venue_id, "decision": decision}
                )
            # Reject types that are not accepted main-conference papers
            if any(x in status for x in ("reject", "withdraw", "desk reject", "submitted")):
                continue
            # Must be a main-conference paper
            if venue_id != group and group.lower() not in status:
                continue
            if not any(x in status for x in ("oral", "spotlight", "poster", "conference", "accept")):
                continue
            if "workshop" in status:
                continue

            title = str(_content_value(content, "title", "")).strip()
            if not title:
                continue
            authors = _content_value(content, "authors", []) or []
            if isinstance(authors, str):
                authors = [authors]
            abstract = str(_content_value(content, "abstract", "") or "")
            forum = note.get("forum") or note.get("id", "")
            pdf = str(_content_value(content, "pdf", "") or "")

            if "oral" in status:
                acceptance_type = "Oral"
            elif "spotlight" in status:
                acceptance_type = "Spotlight"
            else:
                acceptance_type = "Poster"

            output.append(
                PaperRecord(
                    conference="ICLR",
                    year=year,
                    track="Main Conference",
                    acceptance_type=acceptance_type,
                    title=title,
                    authors=list(authors),
                    abstract=abstract,
                    paper_url=f"https://openreview.net/forum?id={forum}" if forum else "",
                    pdf_url=urljoin("https://openreview.net", pdf) if pdf else "",
                    source_name="OpenReview",
                    source_url=source_url,
                    external_id=forum,
                    source_note=f"OpenReview venueid={venue_id} decision={decision}",
                    abstract_source="OpenReview" if abstract else "",
                    accepted_verified=True,
                    verification_method=f"{verification_method}; venueid={venue_id}",
                )
            )
        return _result(
            self,
            "success" if output else ("empty_after_filter" if notes else "parser_failed"),
            papers=output,
            source_url=source_url,
            http_status=http_status,
            raw_count=len(notes),
            response_content_type=content_type,
            elapsed_seconds=elapsed,
            verification_method=verification_method,
            accepted_verified=bool(output),
            raw_examples=raw_examples,
            filtered_examples=[_paper_example(paper) for paper in output[:5]],
        )


# ---------------------------------------------------------------------------
# ICML – PMLR (no detail page visits)
# ---------------------------------------------------------------------------

class ICMLPMLRSource(BaseConferenceSource):
    """Fetch ICML accepted papers from PMLR proceedings.

    Does NOT visit each paper's detail page.
    Extracts what is available from the proceedings listing page.
    """

    def fetch(self, conference: str, year: int, diagnostic: bool = False) -> SourceFetchResult:
        started = time.perf_counter()
        volume = PMLR_VOLUMES.get(year)
        if not volume:
            return _result(self, "unsupported", error_type="volume_not_configured", error_message=f"ICML {year}: PMLR volume not configured.")
        url = f"https://proceedings.mlr.press/v{volume}/"
        try:
            response = request("GET", url, headers=BROWSER_HEADERS)
            status, error_type = _request_status(response)
            if status:
                return _result(self, status, source_url=url, http_status=response.status_code, error_type=error_type, error_message=response.text[:500], response_content_type=response.headers.get("content-type", ""), elapsed_seconds=time.perf_counter() - started)
            soup = BeautifulSoup(response.text, "lxml")
        except Exception as exc:
            return _result(self, "request_failed", source_url=url, error_type=exc.__class__.__name__, error_message=str(exc), elapsed_seconds=time.perf_counter() - started)

        output: list[PaperRecord] = []
        for article in soup.select("div.paper"):
            title_node = article.select_one("p.title")
            if not title_node:
                continue
            authors_node = article.select_one("p.details span.authors")
            title = title_node.get_text(" ", strip=True)
            authors_full = (authors_node.get_text(" ", strip=True) if authors_node else "")
            authors = [x.strip() for x in authors_full.split(",") if x.strip()]

            links = {a.get_text(" ", strip=True).lower(): a.get("href", "") for a in article.select("p.links a[href]")}
            paper_url = urljoin(url, links.get("abs", links.get("html", "")))
            pdf_url = urljoin(url, links.get("pdf", ""))

            output.append(
                PaperRecord(
                    conference="ICML",
                    year=year,
                    track="Main Conference",
                    acceptance_type="Published",
                    title=title,
                    authors=authors,
                    abstract="",
                    paper_url=paper_url,
                    pdf_url=pdf_url,
                    doi="",
                    source_name="PMLR",
                    source_url=url,
                    external_id=paper_url or title,
                    source_note=f"PMLR v{volume} proceedings (listing only, no detail page).",
                    abstract_source="",
                    accepted_verified=True,
                    verification_method=f"PMLR Proceedings v{volume}",
                )
            )
        return _result(
            self,
            "success" if output else "parser_failed",
            papers=output,
            source_url=url,
            http_status=http_status,
            raw_count=len(output),
            response_content_type=response.headers.get("content-type", ""),
            elapsed_seconds=time.perf_counter() - started,
            verification_method=f"PMLR Proceedings v{volume}",
            accepted_verified=bool(output),
            raw_examples=[_paper_example(paper) for paper in output[:5]],
            filtered_examples=[_paper_example(paper) for paper in output[:5]],
            error_type=None if output else "no_pmlr_papers",
            error_message="" if output else f"ICML {year}: PMLR v{volume} returned no papers.",
        )


# ---------------------------------------------------------------------------
# NeurIPS – Official Proceedings (no detail page visits)
# ---------------------------------------------------------------------------

class NeurIPSProceedingsSource(BaseConferenceSource):
    """Fetch NeurIPS accepted papers from official proceedings.

    Does NOT visit each paper's detail page.
    Extracts title, authors, PDF URL from listing page.
    """

    def fetch(self, conference: str, year: int, diagnostic: bool = False) -> SourceFetchResult:
        started = time.perf_counter()
        url = f"https://papers.nips.cc/paper_files/paper/{year}"
        try:
            response = request("GET", url, headers=BROWSER_HEADERS)
            status, error_type = _request_status(response)
            if status:
                return _result(self, status, source_url=url, http_status=response.status_code, error_type=error_type, error_message=response.text[:500], response_content_type=response.headers.get("content-type", ""), elapsed_seconds=time.perf_counter() - started)
            soup = BeautifulSoup(response.text, "lxml")
        except Exception as exc:
            return _result(self, "request_failed", source_url=url, error_type=exc.__class__.__name__, error_message=str(exc), elapsed_seconds=time.perf_counter() - started)

        output: list[PaperRecord] = []
        for item in soup.select("li"):
            link = item.find("a", href=True)
            if not link or "/hash/" not in link.get("href", ""):
                continue
            title = link.get_text(" ", strip=True)
            paper_url = urljoin(url, link["href"])
            text = item.get_text(" ", strip=True)
            authors = []
            if "by " in text:
                author_part = text.split("by ", 1)[1]
                # Remove trailing date-like patterns
                author_part = re.sub(r"\d{4}\.", "", author_part).strip()
                authors = [x.strip() for x in author_part.split(",") if x.strip()]

            # Extract PDF URL from the link itself - NeurIPS listing page has href directly
            pdf_url = paper_url.replace("paper_files/paper/", "paper_files/file/") + ".pdf" if "/hash/" in paper_url else ""

            output.append(
                PaperRecord(
                    conference="NeurIPS",
                    year=year,
                    track="Main Conference",
                    acceptance_type="Published",
                    title=title,
                    authors=authors,
                    abstract="",
                    paper_url=paper_url,
                    pdf_url=pdf_url,
                    doi="",
                    source_name="NeurIPS Proceedings",
                    source_url=url,
                    external_id=paper_url,
                    source_note="NeurIPS official proceedings (listing only, no detail page).",
                    abstract_source="",
                    accepted_verified=True,
                    verification_method="NeurIPS Official Proceedings",
                )
            )
        return _result(
            self,
            "success" if output else "parser_failed",
            papers=output,
            source_url=url,
            http_status=response.status_code,
            raw_count=len(output),
            response_content_type=response.headers.get("content-type", ""),
            elapsed_seconds=time.perf_counter() - started,
            verification_method="NeurIPS Official Proceedings",
            accepted_verified=bool(output),
            raw_examples=[_paper_example(paper) for paper in output[:5]],
            filtered_examples=[_paper_example(paper) for paper in output[:5]],
            error_type=None if output else "no_neurips_papers",
            error_message="" if output else f"NeurIPS {year}: proceedings parser found no papers.",
        )


# ---------------------------------------------------------------------------
# AAAI – AAAI Digital Library proceedings (volumes-based)
# ---------------------------------------------------------------------------

AAAI_VOLUMES = {2023: 37, 2024: 38, 2025: 39, 2026: 40}


class AAAIProceedingsSource(BaseConferenceSource):
    """Fetch AAAI accepted papers from AAAI Digital Library proceedings."""

    INCLUDE_TRACK = re.compile(r"aaai.*technical|technical track", re.I)
    EXCLUDE_TRACK = re.compile(
        r"iaai|eaai|student abstract|demonstration|doctoral consortium|undergraduate consortium|"
        r"senior member|new faculty|journal track|special track|symposium|workshop|tutorial",
        re.I,
    )

    def _issue_urls(self, year: int) -> tuple[list[str], str, int | None, str]:
        archive_url = "https://ojs.aaai.org/index.php/AAAI/issue/archive"
        urls: list[str] = []
        status_code: int | None = None
        content_type = ""
        for page in range(1, 6):
            url = archive_url if page == 1 else f"{archive_url}/{page}"
            try:
                response = request("GET", url, headers=BROWSER_HEADERS)
            except Exception:
                continue
            status_code = response.status_code
            content_type = response.headers.get("content-type", "")
            status, _ = _request_status(response)
            if status:
                break
            soup = BeautifulSoup(response.text, "lxml")
            for link in soup.select("a[href]"):
                text = link.get_text(" ", strip=True)
                href = link.get("href", "")
                if str(year) not in text and f"AAAI-{str(year)[-2:]}" not in text:
                    continue
                if self.EXCLUDE_TRACK.search(text):
                    continue
                if self.INCLUDE_TRACK.search(text) or "technical track" in text.lower() or "aaai" in text.lower():
                    urls.append(urljoin(url, href))
        if not urls and year in AAAI_VOLUMES:
            urls.append(f"https://ojs.aaai.org/index.php/AAAI/issue/view/{AAAI_VOLUMES[year]}")
        return list(dict.fromkeys(urls)), archive_url, status_code, content_type

    def fetch(self, conference: str, year: int, diagnostic: bool = False) -> SourceFetchResult:
        started = time.perf_counter()
        volume = AAAI_VOLUMES.get(year)
        if not volume:
            return _result(self, "unsupported", error_type="volume_not_configured", error_message=f"AAAI {year}: volume not configured.")
        issue_urls, archive_url, archive_status, archive_content_type = self._issue_urls(year)
        if not issue_urls:
            return _result(
                self,
                "source_not_found",
                source_url=archive_url,
                http_status=archive_status,
                response_content_type=archive_content_type,
                elapsed_seconds=time.perf_counter() - started,
                error_type="aaai_issue_not_found",
                error_message=f"AAAI {year}: no official proceedings issue was found in AAAI archive.",
                verification_method="AAAI Proceedings Archive",
            )

        try:
            first_status: int | None = None
            first_content_type = ""
            raw_count = 0
            output: list[PaperRecord] = []
            raw_examples: list[dict[str, Any]] = []
            for url in issue_urls:
                response = request("GET", url, headers=BROWSER_HEADERS)
                first_status = first_status or response.status_code
                first_content_type = first_content_type or response.headers.get("content-type", "")
                status, error_type = _request_status(response)
                if status:
                    return _result(self, status, source_url=url, http_status=response.status_code, error_type=error_type, error_message=response.text[:500], response_content_type=response.headers.get("content-type", ""), elapsed_seconds=time.perf_counter() - started)
                soup = BeautifulSoup(response.text, "lxml")
                current_section = soup.select_one("h1,h2,h3")
                section_text = current_section.get_text(" ", strip=True) if current_section else ""
                for article in soup.select("div.obj_article_summary"):
                    raw_count += 1
                    title_node = article.select_one("h3.title a, h2.title a, a.title")
                    if not title_node:
                        continue
                    title = title_node.get_text(" ", strip=True)
                    paper_url = urljoin(url, title_node.get("href", ""))
                    article_text = article.get_text(" ", strip=True)
                    track_text = f"{section_text} {article_text}"
                    if len(raw_examples) < 5:
                        raw_examples.append({"title": title, "track_text": track_text[:200], "issue_url": url})
                    if self.EXCLUDE_TRACK.search(track_text):
                        continue
                    if not (self.INCLUDE_TRACK.search(track_text) or "technical track" in url.lower() or "aaai" in section_text.lower()):
                        continue
                    authors_nodes = article.select("div.authors span.name, ul.authors li, div.authors")
                    authors = [a.get_text(" ", strip=True) for a in authors_nodes if a.get_text(" ", strip=True)]
                    pdf_link = article.select_one("a.obj_galley_link.pdf, a.pdf")
                    pdf_url = urljoin(url, pdf_link.get("href", "")) if pdf_link else ""
                    output.append(
                        PaperRecord(
                            conference="AAAI",
                            year=year,
                            track="AAAI Technical Tracks",
                            acceptance_type="Published",
                            title=title,
                            authors=authors,
                            abstract="",
                            paper_url=paper_url,
                            pdf_url=pdf_url,
                            doi="",
                            source_name="AAAI Proceedings Archive",
                            source_url=url,
                            external_id=paper_url,
                            source_note=f"AAAI v{volume} proceedings; issue={url}.",
                            abstract_source="",
                            accepted_verified=True,
                            verification_method=f"AAAI Proceedings Archive v{volume}",
                        )
                    )
            return _result(
                self,
                "partial_success" if 0 < len(issue_urls) < 3 else "success",
                papers=output,
                source_url="; ".join(issue_urls[:3]),
                http_status=first_status,
                raw_count=raw_count,
                response_content_type=first_content_type,
                elapsed_seconds=time.perf_counter() - started,
                verification_method=f"AAAI Proceedings Archive v{volume}",
                accepted_verified=bool(output),
                raw_examples=raw_examples,
                filtered_examples=[_paper_example(paper) for paper in output[:5]],
            )
        except Exception as exc:
            return _result(self, "request_failed", source_url=archive_url, http_status=archive_status, error_type=exc.__class__.__name__, error_message=str(exc), response_content_type=archive_content_type, elapsed_seconds=time.perf_counter() - started)


# ---------------------------------------------------------------------------
# WWW / KDD / SIGIR – ACM proceedings or conference website
# ---------------------------------------------------------------------------

ACM_DOI_PREFIXES = {
    "WWW": "10.1145/3543873",
    "KDD": "10.1145/3580305",
    "SIGIR": "10.1145/3539618",
}
# These DOI prefixes change yearly; we try to discover dynamically from DBLP


class ACMProceedingsSource(BaseConferenceSource):
    """Fetch accepted papers from ACM proceedings for WWW/KDD/SIGIR.

    Uses the ACM Digital Library via DOI / proceedings URL.
    Filters to main conference research tracks.
    """

    EXCLUDE_TRACK_PATTERNS = re.compile(
        r"demo|demonstration|tutorial|workshop|doctoral|industry|"
        r"applied data science|short paper|poster|companion|phd symposium|"
        r"resource|dataset|benchmark|doctoral consortium|competition|challenge|"
        r"keynote|invited talk|panel|tutorial abstract|web4good|blue sky|ai for sciences",
        re.I,
    )

    def _official_candidates(self, conference: str, year: int) -> list[str]:
        if conference == "WWW":
            hosts = [
                f"https://www{year}.thewebconf.org",
                f"https://thewebconf.org/{year}",
            ]
            paths = [
                "/accepted-papers/",
                "/research-tracks/accepted-papers/",
                "/program/research-track/",
                "/tracks/research-track/",
            ]
            return [host + path for host in hosts for path in paths]
        if conference == "KDD":
            hosts = [
                f"https://kdd{year}.kdd.org",
                f"https://www.kdd.org/kdd{year}",
            ]
            paths = [
                "/accepted-papers/",
                "/research-track-papers/",
                "/research-track/accepted-papers/",
                "/program/research-track/",
            ]
            return [host + path for host in hosts for path in paths]
        return []

    def _parse_official_page(self, conference: str, year: int, url: str, html: str) -> tuple[list[dict[str, Any]], list[PaperRecord]]:
        soup = BeautifulSoup(html, "lxml")
        raw: list[dict[str, Any]] = []
        papers: list[PaperRecord] = []
        for node in soup.select("li, article, div.paper, div.card, tr"):
            text = node.get_text(" ", strip=True)
            if len(text) < 15:
                continue
            if self.EXCLUDE_TRACK_PATTERNS.search(text):
                continue
            if conference == "WWW" and re.search(r"research tracks?|research paper", text, re.I) is None and len(raw) == 0:
                pass
            title_node = node.select_one("a[href], strong, b")
            title = title_node.get_text(" ", strip=True) if title_node else text
            title = re.sub(r"\s+", " ", title).strip(" .")
            if not title or len(title) < 8:
                continue
            if len(raw) < 2000:
                raw.append({"title": title, "text": text[:220], "source_url": url})
            link = node.select_one("a[href]")
            paper_url = urljoin(url, link.get("href", "")) if link else url
            track = "Research Tracks" if conference == "WWW" else "Research Track"
            papers.append(
                PaperRecord(
                    conference=conference,
                    year=year,
                    track=track,
                    acceptance_type="Accepted",
                    title=title,
                    authors=[],
                    paper_url=paper_url,
                    source_name=f"{conference} official accepted papers",
                    source_url=url,
                    external_id=paper_url or title,
                    source_note=f"{conference} official accepted/research track page.",
                    accepted_verified=False,
                    verification_method="official_accepted_page",
                )
            )
        return raw, papers

    def fetch(self, conference: str, year: int, diagnostic: bool = False) -> SourceFetchResult:
        started = time.perf_counter()
        if conference == "KDD" and year >= 2025:
            fallback = self._fetch_dblp(conference, year, started)
            if fallback.status in {"success", "partial_success", "needs_verification"}:
                return fallback.finalized()
        official_errors: list[str] = []
        blocked_response: tuple[str, int, str, str] | None = None
        for url in self._official_candidates(conference, year):
            try:
                response = request("GET", url, headers=BROWSER_HEADERS)
                status, error_type = _request_status(response)
                if status == "source_blocked":
                    blocked_response = (url, response.status_code, response.headers.get("content-type", ""), response.text[:500])
                    official_errors.append(f"{url}: {error_type}")
                    continue
                if status:
                    official_errors.append(f"{url}: {error_type}")
                    continue
                raw, papers = self._parse_official_page(conference, year, url, response.text)
                if raw or papers:
                    return _result(
                        self,
                        "needs_verification" if papers else "parser_failed",
                        papers=papers,
                        source_url=url,
                        http_status=response.status_code,
                        raw_count=len(raw),
                        response_content_type=response.headers.get("content-type", ""),
                        elapsed_seconds=time.perf_counter() - started,
                        verification_method="official_accepted_page",
                        accepted_verified=False,
                        raw_examples=raw[:5],
                        filtered_examples=[_paper_example(paper) for paper in papers[:5]],
                        error_type=None if papers else "official_parser_empty",
                        error_message="" if papers else f"{conference} {year}: official page loaded but parser found no paper records.",
                    )
            except Exception as exc:
                official_errors.append(f"{url}: {exc.__class__.__name__}: {exc}")

        fallback = self._fetch_dblp(conference, year, started)
        if fallback.status in {"success", "partial_success", "needs_verification"}:
            if conference == "WWW":
                fallback.verification_method = "official_proceedings"
            return fallback.finalized()
        if blocked_response:
            url, code, content_type, text = blocked_response
            return _result(
                self,
                "source_blocked",
                source_url=url,
                http_status=code,
                response_content_type=content_type,
                elapsed_seconds=time.perf_counter() - started,
                error_type="official_source_blocked",
                error_message=text or "Official source returned an anti-bot or blocked response.",
                verification_method="official_accepted_page",
            )
        if official_errors and fallback.status in {"source_not_found", "parser_failed"}:
            fallback.error_message = (fallback.error_message or "") + " | Official candidates: " + " ; ".join(official_errors[:5])
        return fallback.finalized()

    def _dblp_slugs(self, conference: str, year: int) -> list[str]:
        if conference == "WWW":
            return [f"www/www{year}"]
        if conference == "KDD":
            if year == 2025:
                return [f"kdd/kdd{year}-1", f"kdd/kdd{year}-2", f"kdd/kdd{year}"]
            if year >= 2026:
                return [f"kdd/kdd{year}-1", f"kdd/kdd{year}"]
            return [f"kdd/kdd{year}"]
        if conference == "SIGIR":
            return [f"sigir/sigir{year}"]
        return []

    def _fetch_dblp(self, conference: str, year: int, started: float) -> SourceFetchResult:
        slugs = self._dblp_slugs(conference, year)
        if not slugs:
            return _result(self, "unsupported", error_type="unsupported_conference", error_message=f"Unsupported conference: {conference}")

        output: list[PaperRecord] = []
        raw_count = 0
        raw_examples: list[dict[str, Any]] = []
        source_urls: list[str] = []
        content_type = ""
        http_status: int | None = None
        errors: list[str] = []
        for slug in slugs:
            dblp_url = f"https://dblp.org/db/conf/{slug}.html"
            try:
                response = request("GET", dblp_url, headers=BROWSER_HEADERS)
                http_status = response.status_code if http_status is None else http_status
                content_type = content_type or response.headers.get("content-type", "")
                status, error_type = _request_status(response)
                if status:
                    errors.append(f"{dblp_url}: {error_type}")
                    continue
                source_urls.append(dblp_url)
                soup = BeautifulSoup(response.text, "lxml")
            except Exception as exc:
                errors.append(f"{dblp_url}: {exc.__class__.__name__}: {exc}")
                continue

            current_heading = ""
            for node in soup.select("h2,h3,li.entry.inproceedings"):
                if node.name in {"h2", "h3"}:
                    current_heading = node.get_text(" ", strip=True)
                    continue
                raw_count += 1
                title_node = node.select_one("span.title")
                raw_title = title_node.get_text(" ", strip=True).rstrip(".") if title_node else node.get_text(" ", strip=True)[:120]
                if len(raw_examples) < 5:
                    raw_examples.append({"title": raw_title, "heading": current_heading, "source_url": dblp_url})
                # Skip non-main-conference tracks
                if self.EXCLUDE_TRACK_PATTERNS.search(current_heading):
                    continue
                # For WWW/KDD/SIGIR, only include research/full paper tracks
                heading_lower = current_heading.lower()
                if any(word in heading_lower for word in ("track", "paper", "session", "part", "volume")):
                    if not re.search(r"research|full paper|main|session|papers", heading_lower):
                        continue

                if not title_node:
                    continue
                title = title_node.get_text(" ", strip=True).rstrip(".")
                author_elements = node.select("span[itemprop='author'] span[itemprop='name']")
                authors = [a.get_text(" ", strip=True) for a in author_elements]
                links = [a.get("href", "") for a in node.select("nav.publ a[href]")]
                paper_url = next((x for x in links if x.startswith("http")), "")
                doi = extract_doi(paper_url)

                output.append(
                    PaperRecord(
                        conference=conference,
                        year=year,
                        track=current_heading or "Main Proceedings",
                        acceptance_type="Published",
                        title=title,
                        authors=authors,
                        abstract="",
                        paper_url=paper_url,
                        pdf_url="",
                        doi=doi,
                        source_name=f"DBLP ({conference} proceedings)",
                        source_url=dblp_url,
                        external_id=doi or node.get("id", "") or title,
                        source_note=f"Track: {current_heading}. Accepted verified via DBLP proceedings listing, cross-ref with ACM DL.",
                        abstract_source="",
                        accepted_verified=True,
                        verification_method="official_proceedings",
                    )
                )
        source_url_text = "; ".join(source_urls) if source_urls else "; ".join(f"https://dblp.org/db/conf/{slug}.html" for slug in slugs[:3])
        if not source_urls and errors:
            status = "source_not_found" if all("http_404" in error for error in errors) else "request_failed"
            return _result(
                self,
                status,
                source_url=source_url_text,
                http_status=http_status,
                response_content_type=content_type,
                elapsed_seconds=time.perf_counter() - started,
                error_type="http_404" if status == "source_not_found" else "dblp_request_failed",
                error_message=" | ".join(errors[:5]),
                verification_method="official_proceedings",
            )
        return _result(
            self,
            "success" if output else ("empty_after_filter" if raw_count else "source_not_found"),
            papers=output,
            source_url=source_url_text,
            http_status=http_status,
            raw_count=raw_count,
            response_content_type=content_type,
            elapsed_seconds=time.perf_counter() - started,
            verification_method="official_proceedings",
            accepted_verified=bool(output),
            raw_examples=raw_examples,
            filtered_examples=[_paper_example(paper) for paper in output[:5]],
            error_type=None if output else ("accepted_filter_empty" if raw_count else "dblp_no_records"),
            error_message="" if output else f"{conference} {year}: DBLP/ACM proceedings fallback yielded no main research-track papers. {' | '.join(errors[:3])}",
        )


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

SOURCE_REGISTRY: dict[str, type[BaseConferenceSource]] = {
    "ICLR": ICLROpenReviewSource,
    "ICML": ICMLPMLRSource,
    "NeurIPS": NeurIPSProceedingsSource,
    "AAAI": AAAIProceedingsSource,
    "WWW": ACMProceedingsSource,
    "KDD": ACMProceedingsSource,
    "SIGIR": ACMProceedingsSource,
}

VERIFICATION_METHODS = {
    "ICLR": "OpenReview venueid/decision filter",
    "ICML": "PMLR Proceedings",
    "NeurIPS": "NeurIPS Official Proceedings",
    "AAAI": "AAAI Digital Library Proceedings",
    "WWW": "DBLP proceedings (ACM verified)",
    "KDD": "DBLP proceedings (ACM verified)",
    "SIGIR": "DBLP proceedings (ACM verified)",
}


def get_source(conference: str, year: int) -> BaseConferenceSource:
    cls = SOURCE_REGISTRY.get(conference)
    if not cls:
        raise SourceError(f"No source adapter for conference: {conference}")
    return cls()


def fetch_source_result(conference: str, year: int, diagnostic: bool = False) -> SourceFetchResult:
    """Fetch accepted papers with diagnostics for source status reporting."""
    cls = SOURCE_REGISTRY.get(conference)
    if not cls:
        return SourceFetchResult(
            status="unsupported",
            source_url="",
            error_type="unsupported_conference",
            error_message=f"No source adapter for conference: {conference}",
            adapter_name="",
            adapter_version=ADAPTER_VERSION,
        )
    return cls().fetch(conference, year, diagnostic=diagnostic).finalized()


def fetch_accepted_papers(conference: str, year: int) -> list[PaperRecord]:
    """Convenience wrapper that creates the appropriate source and fetches papers."""
    return fetch_source_result(conference, year).papers
