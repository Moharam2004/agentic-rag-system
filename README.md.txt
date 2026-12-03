# Self-Correcting Agentic RAG Engine

A production-grade, evidence-first **Agentic Retrieval-Augmented Generation (RAG)** backend built from scratch with **FastAPI**, **LangGraph**, **Qdrant**, **FlashRank**, and **Groq**.

Unlike standard linear RAG pipelines that blindly pass noisy chunks to an LLM, this system implements a cyclic, self-correcting state machine that routes queries, reranks retrieved candidates with a cross-encoder, grades evidence relevance, automatically rewrites failing queries, and falls back safely when verified context is missing.

---

## Architecture & Agent Workflow

```mermaid
flowchart TD
    A[User Question] --> B{Query Router}
    B -- Casual / Greeting --> C[Direct LLM Response]
    B -- Domain / Document Query --> D[Qdrant Dense Retrieval k=10]
    D --> E[FlashRank Cross-Encoder Reranking top-4]
    E --> F{LLM Relevance Grader}
    F -- Relevant = Yes --> G[Evidence-Grounded Generator + Citations]
    F -- Relevant = No & Retries < 2 --> H[LLM Query Rewriter]
    H --> D
    F -- Relevant = No & Retries >= 2 --> I[Evidence-First Fallback]


Core CapabilitiesAdaptive Query Routing: Separates conversational queries from document-grounded queries using structured LLM outputs (Pydantic).Two-Stage Retrieval & Reranking: Retrieves top-$k$ dense candidates from Qdrant (BAAI/bge-small-en-v1.5) and refines precision with FlashRank (ms-marco-MiniLM-L-12-v2).Self-Correcting Query Loop: Evaluates retrieved chunks for factual relevance; if insufficient, rewrites the search query up to 2 times before answering.Evidence-First Guardrails: Enforces inline source citations ([filename, p.X]) and triggers a deterministic fallback response when verified context is unavailable.Flexible Vector Storage: Supports zero-config embedded local disk storage (./qdrant_storage) out of the box and switches seamlessly to containerized Qdrant via Docker Compose.Tech StackLayerTechnologyAPI FrameworkFastAPI, Uvicorn, Pydantic v2 (pydantic-settings)Agent OrchestrationLangGraph, LangChainLLM InferenceGroq (llama-3.3-70b-versatile)Vector DatabaseQdrant (qdrant-client)Embeddings & RerankingHuggingFace (BAAI/bge-small-en-v1.5), FlashRank (ms-marco-MiniLM-L-12-v2)Document Ingestionpypdf, python-docx, langchain-text-splitters


agentic-rag-system/
├── app/
│   ├── core/
│   │   ├── agent.py          # LangGraph state machine, router, grader, rewriter, & generator
│   │   └── vector_store.py   # Qdrant client & HuggingFace embeddings wrapper
│   ├── services/
│   │   └── parser.py         # PDF, DOCX, TXT/MD extraction & recursive chunking
│   ├── config.py             # Environment configuration via Pydantic BaseSettings
│   ├── main.py               # FastAPI routes (/health, /ingest, /chat)
│   └── schemas.py            # Request & response Pydantic models
├── .env.example              # Environment variable template
├── .gitignore
├── docker-compose.yml        # Optional Qdrant server deployment
├── requirements.txt
└── README.md