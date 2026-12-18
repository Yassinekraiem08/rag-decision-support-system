import re


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = 400, overlap: int = 80):
    if not 0 <= overlap < chunk_size:
        raise ValueError("Overlap must be nonnegative and smaller than the chunk size.")
    text = clean_text(text)

    words = text.split()
    chunks = []

    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]

        chunk = " ".join(chunk_words)
        chunks.append(chunk)

        if end >= len(words):
            break
        start += chunk_size - overlap

    return chunks
