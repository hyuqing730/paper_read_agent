from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

# Resolve data relative to the caller, never inside the installed package.
BASE_DIR = Path.cwd()
load_dotenv(Path(os.getenv("PAPERSCOUT_ENV_FILE", str(BASE_DIR / ".env"))))
DATA_DIR = Path(os.getenv("PAPERSCOUT_DATA_DIR", str(BASE_DIR / "data"))).expanduser().resolve()
DB_PATH = Path(os.getenv("PAPERSCOUT_DB_PATH", str(DATA_DIR / "paper_scout_v2.db"))).expanduser().resolve()
VECTOR_DB_DIR = Path(os.getenv("PAPERSCOUT_VECTOR_DIR", str(DATA_DIR / "chroma_db"))).expanduser().resolve()

CONFERENCES = ["AAAI", "WWW", "KDD", "ICLR", "NeurIPS", "ICML", "SIGIR"]
YEARS = [2024, 2025, 2026]

HTTP_TIMEOUT_SECONDS = float(os.getenv("HTTP_TIMEOUT_SECONDS", "40"))
HTTP_RETRIES = int(os.getenv("HTTP_RETRIES", "2"))
USER_AGENT = os.getenv(
    "PAPERSCOUT_USER_AGENT",
    "PaperScout/3.0 local academic research agent; contact=" + os.getenv("CONTACT_EMAIL", "unset"),
)
CONTACT_EMAIL = os.getenv("CONTACT_EMAIL", "")

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "")
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "180"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))
LLM_MAX_ABSTRACT_CHARS = int(os.getenv("LLM_MAX_ABSTRACT_CHARS", "10000"))

EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "cpu")
EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "64"))

OPENALEX_API_KEY = os.getenv("OPENALEX_API_KEY", "")
SEMANTIC_SCHOLAR_API_KEY = os.getenv("SEMANTIC_SCHOLAR_API_KEY", "")
UNPAYWALL_EMAIL = os.getenv("UNPAYWALL_EMAIL", CONTACT_EMAIL)

BATCH_COMMIT_SIZE = 50
SOURCE_TIMEOUT_PER_GROUP = 300

PMLR_VOLUMES = {2023: 202, 2024: 235, 2025: 267, 2026: 268}
