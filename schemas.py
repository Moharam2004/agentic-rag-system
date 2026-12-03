from pydantic import BaseModel, Field


class IngestResponse(BaseModel):
    filename: str
    chunks_indexed: int
    status: str = "indexed"


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User question for the Agentic RAG system")


class SourceCitation(BaseModel):
    content: str
    source: str
    page: int
    score: float


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceCitation]
    agent_steps: list[str]
    retries: int