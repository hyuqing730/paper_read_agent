from __future__ import annotations

import json
import hashlib
from typing import Any

import numpy as np

from .config import EMBEDDING_BATCH_SIZE, EMBEDDING_DEVICE, EMBEDDING_MODEL_NAME, VECTOR_DB_DIR
from .database import get_vector_index_status

# ---------------------------------------------------------------------------
# Lazy-loaded singleton for the embedding model
# ---------------------------------------------------------------------------

_embedder = None


def _get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(
            EMBEDDING_MODEL_NAME,
            device=EMBEDDING_DEVICE,
        )
    return _embedder


def _text_for_embedding(paper: dict[str, Any]) -> str:
    """Build the text to embed from a paper record."""
    parts = [paper.get("title", "")]
    abstract = (paper.get("abstract") or "").strip()
    if abstract:
        parts.append(abstract)
    parts.append(paper.get("conference", ""))
    parts.append(str(paper.get("year", "")))
    return " [SEP] ".join(parts)


def embedding_source(paper: dict[str, Any]) -> str:
    return "title_abstract" if (paper.get("abstract") or "").strip() else "title_only"


# ---------------------------------------------------------------------------
# ChromaDB vector store wrapper
# ---------------------------------------------------------------------------

try:
    import chromadb
    from chromadb.config import Settings

    _client = None

    def _get_client():
        global _client
        if _client is None:
            VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
            _client = chromadb.PersistentClient(
                path=str(VECTOR_DB_DIR),
                settings=Settings(anonymized_telemetry=False),
            )
        return _client

    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False


# ---------------------------------------------------------------------------
# Embedding utilities
# ---------------------------------------------------------------------------

def compute_embeddings(texts: list[str]) -> np.ndarray:
    """Compute embeddings for a list of texts in batches."""
    model = _get_embedder()
    all_embeddings = []
    for i in range(0, len(texts), EMBEDDING_BATCH_SIZE):
        batch = texts[i : i + EMBEDDING_BATCH_SIZE]
        embeddings = model.encode(batch, show_progress_bar=False, convert_to_numpy=True)
        all_embeddings.append(embeddings)
    return np.vstack(all_embeddings) if all_embeddings else np.array([], dtype=np.float32)


def compute_embedding(text: str) -> list[float]:
    """Compute embedding for a single text."""
    model = _get_embedder()
    return model.encode(text, convert_to_numpy=True).tolist()


# ---------------------------------------------------------------------------
# Index management
# ---------------------------------------------------------------------------

COLLECTION_NAME = "paper_scout_" + hashlib.sha256(EMBEDDING_MODEL_NAME.encode()).hexdigest()[:16]
NP_INDEX_PATH = VECTOR_DB_DIR / f"{COLLECTION_NAME}.npz"


def _get_collection():
    client = _get_client()
    return client.get_or_create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})


def _paper_to_metadata(paper: dict[str, Any]) -> dict[str, str]:
    return {
        "id": str(paper["id"]),
        "conference": paper["conference"],
        "year": str(paper["year"]),
        "title": paper["title"],
        "embedding_source": embedding_source(paper),
    }


def _normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
    if embeddings.size == 0:
        return embeddings.astype(np.float32)
    embeddings = embeddings.astype(np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / np.maximum(norms, 1e-12)


def _load_np_index() -> dict[str, Any]:
    if not NP_INDEX_PATH.exists():
        return {
            "ids": np.array([], dtype=str),
            "embeddings": np.empty((0, 0), dtype=np.float32),
            "metadatas": np.array([], dtype=str),
            "documents": np.array([], dtype=str),
        }
    data = np.load(NP_INDEX_PATH, allow_pickle=False)
    return {
        "ids": data["ids"],
        "embeddings": data["embeddings"],
        "metadatas": data["metadatas"],
        "documents": data["documents"],
    }


def _save_np_index(ids: list[str], embeddings: np.ndarray, metadatas: list[dict[str, str]], documents: list[str]) -> None:
    VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
    temp_path = NP_INDEX_PATH.with_suffix(".tmp.npz")
    np.savez_compressed(
        temp_path,
        ids=np.array(ids, dtype=str),
        embeddings=embeddings.astype(np.float32),
        metadatas=np.array([json.dumps(meta, ensure_ascii=False) for meta in metadatas], dtype=str),
        documents=np.array(documents, dtype=str),
    )
    temp_path.replace(NP_INDEX_PATH)


def _build_np_index(papers: list[dict[str, Any]], conference: str | None = None, year: int | None = None) -> dict[str, Any]:
    current = _load_np_index()
    existing = dict(zip(current["ids"].tolist(), current["documents"].tolist()))
    targets = [p for p in papers if (not conference or p["conference"] == conference) and (year is None or p["year"] == year)]
    changed = {str(p["id"]): p for p in targets if existing.get(str(p["id"])) != _text_for_embedding(p)}
    skipped = len(targets) - len(changed)
    if not changed:
        return {"indexed": 0, "skipped": skipped, "errors": 0, "backend": "numpy"}
    ids = list(changed)
    texts = [_text_for_embedding(p) for p in changed.values()]
    metadatas = [_paper_to_metadata(p) for p in changed.values()]
    try:
        new_embeddings = _normalize_embeddings(compute_embeddings(texts))
        keep = [i for i, pid in enumerate(current["ids"]) if str(pid) not in changed]
        old_ids = [str(current["ids"][i]) for i in keep]
        old_metadatas = [json.loads(current["metadatas"][i]) for i in keep]
        old_documents = [str(current["documents"][i]) for i in keep]
        embeddings = np.vstack([current["embeddings"][keep], new_embeddings]) if keep else new_embeddings
        _save_np_index(old_ids + ids, embeddings, old_metadatas + metadatas, old_documents + texts)
        return {"indexed": len(ids), "skipped": skipped, "errors": 0, "backend": "numpy"}
    except Exception as exc:
        return {"indexed": 0, "skipped": skipped, "errors": len(ids), "error": str(exc), "backend": "numpy"}


def _search_np_index(
    query: str,
    top_k: int = 500,
    conference_filter: list[str] | None = None,
    year_filter: list[int] | None = None,
) -> list[dict[str, Any]]:
    current = _load_np_index()
    if len(current["ids"]) == 0 or current["embeddings"].size == 0:
        return []

    metadatas = [json.loads(x) for x in current["metadatas"].tolist()]
    mask = np.ones(len(metadatas), dtype=bool)
    if conference_filter:
        allowed = set(conference_filter)
        mask &= np.array([meta.get("conference") in allowed for meta in metadatas], dtype=bool)
    if year_filter:
        allowed_years = set(str(y) for y in year_filter)
        mask &= np.array([meta.get("year") in allowed_years for meta in metadatas], dtype=bool)
    if not mask.any():
        return []

    query_embedding = _normalize_embeddings(np.array([compute_embedding(query)], dtype=np.float32))[0]
    embeddings = current["embeddings"][mask]
    ids = current["ids"][mask]
    filtered_meta = [meta for meta, keep in zip(metadatas, mask) if keep]
    scores = embeddings @ query_embedding
    limit = min(top_k, len(scores))
    if limit <= 0:
        return []
    top_indices = np.argpartition(-scores, limit - 1)[:limit]
    top_indices = top_indices[np.argsort(-scores[top_indices])]

    output: list[dict[str, Any]] = []
    for idx in top_indices:
        meta = filtered_meta[int(idx)]
        output.append({
            "paper_id": int(ids[int(idx)]),
            "semantic_score": round(max(0.0, float(scores[int(idx)])), 6),
            "conference": meta.get("conference", ""),
            "year": int(meta.get("year", 0)),
            "title": meta.get("title", ""),
            "embedding_source": meta.get("embedding_source", ""),
        })
    return output


def build_index(papers: list[dict[str, Any]], conference: str | None = None, year: int | None = None) -> dict[str, int]:
    """Build or update the vector index for the given papers.

    Returns stats: indexed, skipped, errors.
    """
    if not CHROMA_AVAILABLE:
        return _build_np_index(papers, conference, year)

    # Filter papers that need embedding
    to_index = []
    for p in papers:
        if conference and p["conference"] != conference:
            continue
        if year is not None and p["year"] != year:
            continue
        to_index.append(p)

    if not to_index:
        return {"indexed": 0, "skipped": 0, "errors": 0}

    try:
        collection = _get_collection()
    except Exception as exc:
        return {"indexed": 0, "skipped": 0, "errors": len(to_index), "error": str(exc)}
    existing = collection.get(ids=[str(p["id"]) for p in to_index], include=["documents"])
    existing_text = dict(zip(existing["ids"], existing["documents"]))

    texts = []
    ids = []
    metadatas = []
    skipped = 0

    for paper in to_index:
        pid = str(paper["id"])
        text = _text_for_embedding(paper)
        # Skip if already indexed and text hasn't changed
        if existing_text.get(pid) == text:
            skipped += 1
            continue
        texts.append(text)
        ids.append(pid)
        metadatas.append(_paper_to_metadata(paper))

    if not texts:
        return {"indexed": 0, "skipped": skipped, "errors": 0}

    # Compute embeddings in batch
    try:
        embeddings = compute_embeddings(texts)
        collection.upsert(
            ids=ids,
            embeddings=embeddings.tolist(),
            metadatas=metadatas,
            documents=texts,
        )
        return {"indexed": len(ids), "skipped": skipped, "errors": 0}
    except Exception as exc:
        return {"indexed": 0, "skipped": skipped, "errors": len(ids), "error": str(exc)}


def rebuild_index(papers: list[dict[str, Any]]) -> dict[str, int]:
    """Delete and rebuild the entire vector index."""
    if NP_INDEX_PATH.exists():
        NP_INDEX_PATH.unlink()
    if CHROMA_AVAILABLE:
        try:
            client = _get_client()
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
    return build_index(papers)


def index_status() -> dict[str, Any]:
    """Get index status from the database and ChromaDB."""
    db_status = get_vector_index_status()
    chroma_count = 0
    chroma_available = False
    backend = "none"
    if CHROMA_AVAILABLE:
        try:
            collection = _get_collection()
            chroma_count = collection.count()
            chroma_available = True
            backend = "chroma"
        except Exception:
            chroma_available = False
    if not chroma_available and NP_INDEX_PATH.exists():
        try:
            chroma_count = int(len(_load_np_index()["ids"]))
            backend = "numpy"
        except Exception:
            chroma_count = 0
    return {
        "chroma_available": chroma_available,
        "chroma_count": chroma_count,
        "backend": backend,
        "per_conference": db_status,
    }


def search(
    query: str,
    top_k: int = 500,
    conference_filter: list[str] | None = None,
    year_filter: list[int] | None = None,
) -> list[dict[str, Any]]:
    """Semantic search over the vector index.

    Returns list of dicts with id, score, metadata.
    """
    if not CHROMA_AVAILABLE:
        return _search_np_index(query, top_k, conference_filter, year_filter)
    try:
        collection = _get_collection()
    except Exception as exc:
        raise RuntimeError("Cannot open Chroma index") from exc
    if collection.count() == 0:
        return []

    query_embedding = compute_embedding(query)
    where_filter = None
    conditions = []

    if conference_filter:
        conditions.append({"conference": {"$in": conference_filter}})
    if year_filter:
        str_years = [str(y) for y in year_filter]
        conditions.append({"year": {"$in": str_years}})

    if conditions:
        if len(conditions) == 1:
            where_filter = conditions[0]
        else:
            where_filter = {"$and": conditions}

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
        where=where_filter,
        include=["metadatas", "distances", "documents"],
    )

    output = []
    if results["ids"] and results["ids"][0]:
        for idx, pid in enumerate(results["ids"][0]):
            distance = results["distances"][0][idx] if results["distances"] else 0
            # Convert cosine distance to similarity score (1 - distance)
            similarity = max(0, 1.0 - float(distance))
            meta = results["metadatas"][0][idx] if results["metadatas"] else {}
            output.append({
                "paper_id": int(pid),
                "semantic_score": round(similarity, 6),
                "conference": meta.get("conference", ""),
                "year": int(meta.get("year", 0)),
                "title": meta.get("title", ""),
                "embedding_source": meta.get("embedding_source", ""),
            })

    return output
