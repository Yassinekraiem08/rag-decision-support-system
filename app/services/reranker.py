import os
from concurrent.futures import ThreadPoolExecutor

from app.services.provider import get_client


def _score_chunk(
    query: str, chunk: str, filename: str, vector_score: float
) -> tuple[str, str, float]:
    """Score a single chunk — runs concurrently in parallel reranking."""
    prompt = f"""You are a retrieval reranker.

Question: {query}

Candidate chunk: {chunk[:800]}

Rate relevance 1-10. Return only the number."""

    try:
        response = get_client().chat.completions.create(
            model=os.getenv("LLM_MODEL", "gpt-4.1-mini"),
            messages=[
                {"role": "system", "content": "You score retrieval relevance."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=5,
        )
        rerank_score = float(response.choices[0].message.content.strip())
        if not 1 <= rerank_score <= 10:
            rerank_score = 0.0
    except Exception:
        rerank_score = 0.0

    return (chunk, filename, vector_score + rerank_score)


def rerank_chunks(query: str, retrieved_chunks: list[tuple[str, str, float]], top_k: int = 3):
    """Issue one call per passage, preserving retrieval order for tied scores."""
    if not retrieved_chunks:
        return []
    with ThreadPoolExecutor(max_workers=min(len(retrieved_chunks), 6)) as executor:
        futures = [executor.submit(_score_chunk, query, *chunk) for chunk in retrieved_chunks]
        scored = [future.result() for future in futures]

    scored.sort(key=lambda x: x[2], reverse=True)
    return scored[:top_k]
