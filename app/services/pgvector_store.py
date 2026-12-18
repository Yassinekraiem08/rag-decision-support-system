import math
import os
from concurrent.futures import ThreadPoolExecutor
from itertools import batched

from sqlalchemy import delete, func, select

from app.core.database import SessionLocal
from app.models.chunk import Chunk
from app.models.document import Document
from app.services.embeddings import generate_embedding, generate_embeddings


def clear_database():
    with SessionLocal.begin() as db:
        db.execute(delete(Chunk))
        db.execute(delete(Document))


def store_document_chunks(filename: str, chunks: list[str], domain: str = "technical"):
    """Replace a document and its chunks together, even under concurrent uploads."""
    if not chunks or any(not chunk.strip() for chunk in chunks):
        raise ValueError("A document must contain non-empty passages.")

    # Never hold a database connection or write lock while waiting on a provider.
    batches = [list(batch) for batch in batched(chunks, 100)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        vectors = [vector for batch in pool.map(generate_embeddings, batches) for vector in batch]

    with SessionLocal.begin() as db:
        # Serializes even two first uploads where no document exists to lock.
        db.execute(select(func.pg_advisory_xact_lock(func.hashtext(filename))))
        old_ids = select(Document.id).where(Document.filename == filename)
        db.execute(delete(Chunk).where(Chunk.document_id.in_(old_ids)))
        db.execute(delete(Document).where(Document.filename == filename))

        document = Document(filename=filename, domain=domain)
        db.add(document)
        db.flush()
        db.add_all(
            Chunk(document_id=document.id, content=chunk, embedding=vector)
            for chunk, vector in zip(chunks, vectors, strict=True)
        )


def _nearest(query: str, limit: int, domain_filter: str | None, use_cache: bool):
    # Cache embeddings only. A second process can replace the corpus at any time.
    vector = generate_embedding(query, use_cache=use_cache)
    distance = Chunk.embedding.cosine_distance(vector)
    stmt = (
        select(Chunk.content, Document.filename, distance.label("distance"))
        .join(Document, Chunk.document_id == Document.id)
        .order_by(distance, Chunk.id)
        .limit(limit)
    )
    if domain_filter is not None:
        stmt = stmt.where(Document.domain == domain_filter)
    with SessionLocal() as db:
        return db.execute(stmt).all()


def get_max_vector_score(query: str, domain_filter: str | None = None) -> float:
    """Return raw cosine similarity for standalone calibration experiments."""
    rows = _nearest(query, 1, domain_filter, use_cache=True)
    if not rows or not math.isfinite(rows[0].distance):
        return 0.0
    return 1 - float(rows[0].distance)


def search_chunks_in_db(
    query: str,
    top_k: int = 4,
    min_score: float | None = None,
    use_cache: bool = True,
    domain_filter: str | None = None,
    *,
    min_cosine: float | None = None,
) -> list[tuple[str, str, float]]:
    """Gate each candidate on raw cosine before the historical keyword boost.

    The API sets min_cosine. Evaluation scripts can still run ungated searches.
    """
    if min_score is None:
        min_score = float(os.getenv("RETRIEVAL_MIN_SCORE", "0.5"))

    keywords = query.lower().split()
    results = []
    for content, filename, distance in _nearest(query, max(10, top_k), domain_filter, use_cache):
        cosine = 1 - float(distance)
        if not math.isfinite(cosine) or (min_cosine is not None and cosine < min_cosine):
            continue
        lowered = content.lower()
        score = cosine + 0.1 * sum(lowered.count(word) for word in keywords)
        if score >= min_score:
            results.append((content, filename, score))
    results.sort(key=lambda item: item[2], reverse=True)
    return results[:top_k]
