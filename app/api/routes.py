import re

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from pypdf.errors import PdfReadError

from app.schemas.ingest import IngestResponse
from app.schemas.query import (
    QueryRequest,
    QueryResponse,
    RetrievedChunk,
    VerificationResult,
)
from app.services.chunking import chunk_text
from app.services.confidence import calculate_confidence
from app.services.generation import format_answer_with_references, generate_answer
from app.services.pgvector_store import search_chunks_in_db, store_document_chunks
from app.services.reranker import rerank_chunks
from app.services.verifier import verify_answer
from app.utils.loaders import load_uploaded_pdf_file, load_uploaded_text_file

router = APIRouter()


def classify_domain(filename: str) -> str:
    """Treat Gutenberg filenames as literary documents."""
    if re.fullmatch(r"pg\d+\.txt", filename, re.IGNORECASE):
        return "literary"
    return "technical"


@router.post("/ingest", response_model=IngestResponse)
async def ingest_document(file: UploadFile = File(...)):
    filename = (file.filename or "").strip()
    if not filename or re.search(r"[/\\\x00-\x1f]", filename):
        raise HTTPException(400, "Provide a filename without a directory.")
    try:
        if filename.lower().endswith(".txt"):
            text = await load_uploaded_text_file(file)
        elif filename.lower().endswith(".pdf"):
            text = await load_uploaded_pdf_file(file)
        else:
            raise HTTPException(400, "Upload a .txt or .pdf file.")
    except (UnicodeDecodeError, PdfReadError) as error:
        raise HTTPException(400, "Could not read the document.") from error

    chunks = chunk_text(text, chunk_size=200, overlap=40)
    if not chunks:
        raise HTTPException(400, "No readable text in the document.")
    await run_in_threadpool(
        store_document_chunks, filename, chunks, domain=classify_domain(filename)
    )
    return IngestResponse(filename=filename, chunks_stored=len(chunks))


def _refuse(reason: str, verdict: str = "UNSUPPORTED") -> QueryResponse:
    return QueryResponse(
        answer="I couldn't verify an answer from the available documents.",
        references=[],
        confidence=0.0,
        confidence_reasoning=reason,
        verification=VerificationResult(verdict=verdict, reason=reason),
        retrieved_chunks=[],
    )


@router.post("/query", response_model=QueryResponse)
def query_rag(request: QueryRequest) -> QueryResponse:
    retrieved = search_chunks_in_db(
        request.question, top_k=6, domain_filter="technical", min_cosine=0.43
    )
    if not retrieved:
        return _refuse("No technical passage met the retrieval thresholds.")

    reranked = rerank_chunks(request.question, retrieved, top_k=3)
    answer = generate_answer(request.question, reranked)
    try:
        formatted = format_answer_with_references(answer, reranked)
    except ValueError:
        return _refuse("The response lacked valid passage citations.")

    verification = verify_answer(request.question, answer, reranked)
    if verification["verdict"] != "SUPPORTED":
        return _refuse("The verifier could not confirm all cited claims.", verification["verdict"])

    confidence = calculate_confidence(reranked, verification["verdict"])
    return QueryResponse(
        answer=formatted["answer"],
        references=formatted["references"],
        confidence=confidence["confidence"],
        confidence_reasoning=confidence["reasoning"],
        verification=VerificationResult(**verification),
        retrieved_chunks=[
            RetrievedChunk(content=chunk, filename=filename, score=score)
            for chunk, filename, score in reranked
        ],
    )


@router.post("/query/stream")
def query_rag_stream(request: QueryRequest):
    # Buffer generation. Already delivered tokens cannot be recalled if verification fails.
    result = query_rag(request)
    parts = [result.answer]
    if result.references:
        parts.append("\n\n" + "\n".join(result.references))
    return StreamingResponse(iter(parts), media_type="text/plain")
