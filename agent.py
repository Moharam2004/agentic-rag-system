from typing import TypedDict, Literal
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from flashrank import Ranker, RerankRequest

from app.config import settings
from app.core.vector_store import get_vector_store


# --- 1. Shared Graph State ---
class AgentState(TypedDict):
    question: str
    rewritten_query: str
    documents: list[dict]
    relevance_score: str
    retries: int
    answer: str
    steps: list[str]


# --- 2. Structured Outputs for Router & Grader ---
class RouteDecision(BaseModel):
    route: Literal["retrieve", "direct"] = Field(
        description="Choose 'retrieve' if the question requires searching uploaded documents, or 'direct' for general greetings/chitchat."
    )


class GradeDecision(BaseModel):
    relevant: Literal["yes", "no"] = Field(
        description="'yes' if the retrieved chunks contain facts relevant to answering the question, else 'no'."
    )


# --- 3. Initialize LLM & Reranker ---
llm = ChatGroq(
    api_key=settings.groq_api_key,
    model=settings.llm_model,
    temperature=0,
)
reranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2")


# --- 4. Graph Nodes ---
def route_query(state: AgentState) -> Literal["retrieve", "generate_direct"]:
    router = llm.with_structured_output(RouteDecision)
    decision = router.invoke(
        [
            SystemMessage(
                content="You are a query router. Route questions that could relate to user documents or domain knowledge to 'retrieve'. Only route casual greetings (e.g., 'hi', 'hello') to 'direct'."
            ),
            HumanMessage(content=state["question"]),
        ]
    )
    return "retrieve" if decision.route == "retrieve" else "generate_direct"


def retrieve_and_rerank(state: AgentState) -> dict:
    query = state.get("rewritten_query") or state["question"]
    steps = list(state.get("steps", []))
    steps.append(f"Searching & reranking for: '{query}'")

    store = get_vector_store()
    raw_docs = store.similarity_search(query, k=10)

    if not raw_docs:
        return {"documents": [], "steps": steps}

    passages = [
        {
            "id": idx,
            "text": doc.page_content,
            "meta": doc.metadata,
        }
        for idx, doc in enumerate(raw_docs)
    ]
    rerank_req = RerankRequest(query=query, passages=passages)
    ranked = reranker.rerank(rerank_req)[:4]

    top_docs = [
        {
            "content": item["text"],
            "source": item["meta"].get("source", "unknown"),
            "page": item["meta"].get("page", 1),
            "score": round(float(item["score"]), 4),
        }
        for item in ranked
    ]
    return {"documents": top_docs, "steps": steps}


def grade_documents(state: AgentState) -> dict:
    steps = list(state.get("steps", []))
    docs = state.get("documents", [])

    if not docs:
        steps.append("Grader: No documents found in vector store.")
        return {"relevance_score": "no", "steps": steps}

    context_preview = "\n\n".join(
        f"[{d['source']} p.{d['page']}]: {d['content'][:400]}" for d in docs
    )
    grader = llm.with_structured_output(GradeDecision)
    result = grader.invoke(
        [
            SystemMessage(
                content="Determine whether the retrieved document excerpts contain useful evidence to answer the user's question."
            ),
            HumanMessage(
                content=f"Question: {state['question']}\n\nRetrieved Excerpts:\n{context_preview}"
            ),
        ]
    )
    steps.append(f"Grader decision: relevant={result.relevant}")
    return {"relevance_score": result.relevant, "steps": steps}


def decide_after_grading(state: AgentState) -> Literal["generate", "rewrite", "fallback"]:
    if state["relevance_score"] == "yes":
        return "generate"
    if state.get("retries", 0) < 2:
        return "rewrite"
    return "fallback"


def rewrite_query(state: AgentState) -> dict:
    retries = state.get("retries", 0) + 1
    current_q = state.get("rewritten_query") or state["question"]
    steps = list(state.get("steps", []))

    rewritten = llm.invoke(
        [
            SystemMessage(
                content="Rewrite the search query into a clearer, keyword-rich query optimized for semantic document retrieval. Return only the rewritten query text."
            ),
            HumanMessage(content=f"Original question: {state['question']}\nPrevious query: {current_q}"),
        ]
    ).content.strip()

    steps.append(f"Retry {retries}: Rewrote query to '{rewritten}'")
    return {"rewritten_query": rewritten, "retries": retries, "steps": steps}


def generate_answer(state: AgentState) -> dict:
    steps = list(state.get("steps", []))
    steps.append("Generating grounded answer with citations.")

    formatted_context = "\n\n".join(
        f"Source: {d['source']} (Page {d['page']})\nContent: {d['content']}"
        for d in state["documents"]
    )
    response = llm.invoke(
        [
            SystemMessage(
                content=(
                    "You are a precise research assistant. Answer the user's question using ONLY the provided context. "
                    "Cite sources inline like [filename, p.X]. If the context does not fully answer the question, state what is missing."
                )
            ),
            HumanMessage(content=f"Context:\n{formatted_context}\n\nQuestion: {state['question']}"),
        ]
    )
    return {"answer": response.content, "steps": steps}


def generate_direct(state: AgentState) -> dict:
    steps = list(state.get("steps", []))
    steps.append("Direct response (no document retrieval needed).")
    response = llm.invoke(
        [
            SystemMessage(content="You are a helpful AI assistant for an Agentic RAG knowledge system."),
            HumanMessage(content=state["question"]),
        ]
    )
    return {"answer": response.content, "documents": [], "steps": steps}


def generate_fallback(state: AgentState) -> dict:
    steps = list(state.get("steps", []))
    steps.append("Fallback triggered: Insufficient verified evidence after retries.")
    return {
        "answer": "I could not find sufficient verified information in your uploaded documents to answer this question accurately. Please upload relevant documents or rephrase your query.",
        "steps": steps,
    }


# --- 5. Assemble & Compile the StateGraph ---
workflow = StateGraph(AgentState)

workflow.add_node("retrieve", retrieve_and_rerank)
workflow.add_node("grade", grade_documents)
workflow.add_node("rewrite", rewrite_query)
workflow.add_node("generate", generate_answer)
workflow.add_node("generate_direct", generate_direct)
workflow.add_node("fallback", generate_fallback)

workflow.add_conditional_edges(
    START,
    route_query,
    {"retrieve": "retrieve", "generate_direct": "generate_direct"},
)
workflow.add_edge("retrieve", "grade")
workflow.add_conditional_edges(
    "grade",
    decide_after_grading,
    {"generate": "generate", "rewrite": "rewrite", "fallback": "fallback"},
)
workflow.add_edge("rewrite", "retrieve")
workflow.add_edge("generate", END)
workflow.add_edge("generate_direct", END)
workflow.add_edge("fallback", END)

agent_app = workflow.compile()