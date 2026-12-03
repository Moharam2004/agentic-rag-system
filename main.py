from fastapi import FastAPI, UploadFile, File, HTTPException
from app.schemas import IngestResponse, ChatRequest, ChatResponse
from app.services.parser import parse_and_chunk
from app.core.vector_store import add_documents_to_store
from app.core.agent import agent_app

app = FastAPI(
    title="Agentic RAG Engine",
    description="Self-correcting Agentic RAG API powered by LangGraph, Qdrant, FlashRank, and Groq.",
    version="1.0.0",
)


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/ingest", response_model=IngestResponse)
async def ingest_document(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")

    file_bytes = await file.read()
    try:
        chunks = parse_and_chunk(file_bytes, file.filename)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    count = add_documents_to_store(chunks)
    return IngestResponse(filename=file.filename, chunks_indexed=count)


@app.post("/chat", response_model=ChatResponse)
async def chat_with_agent(request: ChatRequest):
    initial_state = {
        "question": request.question,
        "rewritten_query": "",
        "documents": [],
        "relevance_score": "no",
        "retries": 0,
        "answer": "",
        "steps": [],
    }
    result = await agent_app.ainvoke(initial_state)
    return ChatResponse(
        answer=result["answer"],
        sources=result["documents"],
        agent_steps=result["steps"],
        retries=result["retries"],
    )