from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

EVIDENCE_LEVELS = {
    "title_only",
    "title_abstract",
}
SCREENING_STAGES = {
    "metadata",
    "prefilter",
    "abstract_screening",
    "manual_review",
    "completed",
}
TITLE_DECISIONS = {"纳入候选", "待定", "排除候选"}
ABSTRACT_DECISIONS = {
    "纳入候选",
    "可能相关",
    "待补摘要",
    "排除候选",
}
FINAL_DECISIONS = {"最终纳入", "最终排除", "人工待定"}
ABSTRACT_STATUSES = {"original", "enriched", "missing"}
EMBEDDING_SOURCES = {"title_only", "title_abstract"}
ACCEPTED_VERIFIED_STATUSES = {"verified", "not_published", "needs_verification"}
SOURCE_RUN_STATUSES = {
    "success",
    "partial_success",
    "not_published",
    "source_not_found",
    "source_blocked",
    "request_failed",
    "parser_failed",
    "empty_after_filter",
    "unsupported",
    "needs_verification",
}


@dataclass(slots=True)
class PaperRecord:
    conference: str
    year: int
    track: str
    acceptance_type: str
    title: str
    authors: list[str] = field(default_factory=list)
    abstract: str = ""
    paper_url: str = ""
    pdf_url: str = ""
    doi: str = ""
    source_name: str = ""
    source_url: str = ""
    external_id: str = ""
    source_note: str = ""
    abstract_source: str = ""
    doi_source: str = ""
    pdf_source: str = ""
    accepted_verified: bool = True
    verification_method: str = ""
    enrichment_status: str = ""
    enrichment_error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SourceFetchResult:
    status: str
    papers: list[PaperRecord] = field(default_factory=list)
    source_url: str = ""
    http_status: int | None = None
    raw_count: int = 0
    filtered_count: int = 0
    error_type: str | None = None
    error_message: str | None = None
    response_content_type: str = ""
    elapsed_seconds: float = 0.0
    adapter_name: str = ""
    adapter_version: str = ""
    checked_at: str = ""
    verification_method: str = ""
    accepted_verified: bool = False
    raw_examples: list[dict[str, Any]] = field(default_factory=list)
    filtered_examples: list[dict[str, Any]] = field(default_factory=list)

    def finalized(self) -> "SourceFetchResult":
        if self.status not in SOURCE_RUN_STATUSES:
            raise ValueError(f"Invalid source status: {self.status}")
        if self.filtered_count == 0 and self.papers:
            self.filtered_count = len(self.papers)
        if self.raw_count > 0 and self.filtered_count == 0:
            self.status = "empty_after_filter"
            if not self.error_type:
                self.error_type = "accepted_filter_empty"
            if not self.error_message:
                self.error_message = "Raw source records were found, but accepted-only filtering returned zero papers."
        return self

    def to_dict(self, include_papers: bool = True) -> dict[str, Any]:
        data = asdict(self.finalized())
        if not include_papers:
            data.pop("papers", None)
        else:
            data["papers"] = [paper.to_dict() for paper in self.papers]
        return data


class EvidenceQuote(BaseModel):
    model_config = ConfigDict(extra="forbid")
    criterion: str = Field(min_length=1)
    field: Literal["title", "abstract"]
    quote: str = Field(min_length=1)


class AbstractScreenResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    abstract_screen_decision: Literal["纳入候选", "可能相关", "排除候选"]
    relevance_score: float = Field(ge=0, le=5)
    confidence: float = Field(ge=0, le=1)
    topic_match: int = Field(ge=0, le=5)
    method_clarity: int = Field(ge=0, le=5)
    matched_criteria: list[str]
    missing_information: list[str]
    screening_reason: str = Field(min_length=1)
    next_check: Literal["manual_review", "none"]
    evidence: list[EvidenceQuote] = Field(min_length=1)

    @field_validator("screening_reason")
    @classmethod
    def nonblank_reason(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("screening_reason must not be blank")
        return value


class ResearchConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    project_name: str = Field(min_length=1)
    research_goal: str = Field(min_length=1)
    conferences: list[str] = Field(min_length=1)
    years: list[int] = Field(min_length=1)
    include_criteria: str = ""
    exclude_criteria: str = ""
    required_keywords: str = ""
    optional_keywords: str = ""
    negative_keywords: str = ""
    synonyms: str = ""
    abbreviations: str = ""
    method_taxonomy: str = ""
    include_no_abstract: bool = True
    prefilter_limit: int = Field(default=500, ge=1, le=50000)
    top_k: int = Field(default=500, ge=1, le=10000)
    screening_prompt: str = ""
    prompt_version: str = "v2"
    retrieval: Literal["hybrid", "lexical"] = "hybrid"

    @field_validator("project_name", "research_goal")
    @classmethod
    def required_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value.strip()

    @field_validator("conferences")
    @classmethod
    def supported_conferences(cls, values: list[str]) -> list[str]:
        from .config import CONFERENCES
        if any(value not in CONFERENCES for value in values):
            raise ValueError(f"conferences must be drawn from {CONFERENCES}")
        return sorted(set(values))

    @field_validator("years")
    @classmethod
    def valid_years(cls, values: list[int]) -> list[int]:
        if any(value < 1900 or value > 2100 for value in values):
            raise ValueError("years must be between 1900 and 2100")
        return sorted(set(values))
