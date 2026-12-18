import os

from app.services.cache import TTLCache
from app.services.provider import get_client

embedding_cache = TTLCache(ttl_seconds=3600)


def generate_embedding(text: str, *, use_cache: bool = True):
    return generate_embeddings([text], use_cache=use_cache)[0]


def generate_embeddings(texts: list[str], *, use_cache: bool = True):
    model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    results = [embedding_cache.get((model, t)) if use_cache else None for t in texts]
    missing = [i for i, value in enumerate(results) if value is None]
    if missing:
        response = get_client().embeddings.create(model=model, input=[texts[i] for i in missing])
        ordered = sorted(response.data, key=lambda item: item.index)
        if [item.index for item in ordered] != list(range(len(missing))):
            raise ValueError("Embedding response does not match the requested batch.")
        for i, item in zip(missing, ordered, strict=True):
            results[i] = item.embedding
            if use_cache:
                embedding_cache.set((model, texts[i]), item.embedding)
    return results
