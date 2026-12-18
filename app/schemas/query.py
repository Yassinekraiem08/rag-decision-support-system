from typing import Annotated

from pydantic import BaseModel, StringConstraints


class QueryRequest(BaseModel):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2048)
    ]


class RetrievedChunk(BaseModel):
    content: str
    filename: str
    score: float


class VerificationResult(BaseModel):
    verdict: str
    reason: str


class QueryResponse(BaseModel):
    answer: str
    references: list[str]
    confidence: float
    confidence_reasoning: str
    verification: VerificationResult
    retrieved_chunks: list[RetrievedChunk]
