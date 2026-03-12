"""
RAG Query Engine — handles context-aware Q&A with dual-mode responses.
Returns both plain LLM and RAG-augmented answers with token counts, costs, and citations.
"""
import logging
import time
from typing import List, Dict, Any, Tuple

from langchain.schema import Document, HumanMessage, SystemMessage, AIMessage

from utils.llm_manager import count_tokens, calculate_cost, get_llm
from utils.embeddings_manager import get_embeddings
from utils.vector_store import search_with_scores
from utils.config_loader import get_active_model_name

logger = logging.getLogger(__name__)

# Per-session conversation history: {session_id: [messages]}
_conversation_history: Dict[str, List[dict]] = {}

SYSTEM_PROMPT = """You are a helpful, knowledgeable assistant. 
Answer questions clearly and concisely. 
If you are uncertain about something, say so honestly.
Maintain a professional yet friendly tone."""

RAG_SYSTEM_PROMPT = """You are a helpful assistant that answers questions based on the provided context documents.
Use the context to answer the question accurately. 
When you use information from the context, reference it naturally in your answer.
If the context doesn't contain enough information to answer the question, say so and provide what you can from your general knowledge.
Be concise, clear, and helpful."""


def query(
    question: str,
    session_id: str,
    config: dict,
) -> Dict[str, Any]:
    """
    Process a question and return both LLM-only and RAG answers with metadata.
    """
    start_time = time.time()
    model_name = get_active_model_name(config)

    # ── Build conversation history ─────────────────────────────────────────
    if session_id not in _conversation_history:
        _conversation_history[session_id] = []

    history = _conversation_history[session_id]

    # ── Retrieve relevant chunks ───────────────────────────────────────────
    embeddings = get_embeddings(config)
    retrieved = search_with_scores(question, embeddings, config)
    citations = _build_citations(retrieved)

    # ── LLM-only answer ───────────────────────────────────────────────────
    llm_answer, llm_tokens = _get_llm_answer(question, history, config, model_name)

    # ── RAG answer ────────────────────────────────────────────────────────
    rag_answer, rag_tokens = _get_rag_answer(question, history, retrieved, config, model_name)

    # ── Update history with RAG answer (primary) ──────────────────────────
    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": rag_answer})

    # Keep history to last 20 turns
    if len(history) > 40:
        _conversation_history[session_id] = history[-40:]

    # ── Cost calculation ──────────────────────────────────────────────────
    llm_cost = calculate_cost(llm_tokens["input"], llm_tokens["output"], config, model_name)
    rag_cost = calculate_cost(rag_tokens["input"], rag_tokens["output"], config, model_name)

    elapsed = round(time.time() - start_time, 2)

    return {
        "question": question,
        "llm_answer": llm_answer,
        "rag_answer": rag_answer,
        "citations": citations,
        "context_used": len(retrieved) > 0,
        "llm_metrics": {**llm_cost, "response_time_sec": elapsed},
        "rag_metrics": {**rag_cost, "response_time_sec": elapsed},
        "model": model_name,
        "session_id": session_id,
    }


def clear_history(session_id: str):
    """Clear conversation history for a session."""
    if session_id in _conversation_history:
        del _conversation_history[session_id]


def get_history(session_id: str) -> List[dict]:
    return _conversation_history.get(session_id, [])


# ── Private helpers ───────────────────────────────────────────────────────────

def _get_llm_answer(
    question: str,
    history: List[dict],
    config: dict,
    model_name: str,
) -> Tuple[str, dict]:
    """Get answer from LLM without RAG context."""
    try:
        llm = get_llm(config)
        messages = [SystemMessage(content=SYSTEM_PROMPT)]
        messages += _history_to_messages(history[-10:])  # last 5 turns
        messages.append(HumanMessage(content=question))

        prompt_text = SYSTEM_PROMPT + " ".join(m.content for m in messages)
        input_tokens = count_tokens(prompt_text, model_name)

        response = llm.invoke(messages)
        answer = response.content if hasattr(response, "content") else str(response)
        output_tokens = count_tokens(answer, model_name)

        return answer, {"input": input_tokens, "output": output_tokens}
    except Exception as e:
        logger.error(f"LLM error: {e}")
        return f"Error getting LLM response: {str(e)}", {"input": 0, "output": 0}


def _get_rag_answer(
    question: str,
    history: List[dict],
    retrieved: List[Tuple[Document, float]],
    config: dict,
    model_name: str,
) -> Tuple[str, dict]:
    """Get answer from LLM with RAG context."""
    try:
        llm = get_llm(config)

        # Build context block
        if retrieved:
            context_parts = []
            for i, (doc, score) in enumerate(retrieved):
                fname = doc.metadata.get("filename", "unknown")
                page = doc.metadata.get("page", "")
                page_info = f" (page {page})" if page else ""
                context_parts.append(
                    f"[Source {i+1}: {fname}{page_info}]\n{doc.page_content}"
                )
            context = "\n\n---\n\n".join(context_parts)
            user_message = f"Context:\n{context}\n\nQuestion: {question}"
        else:
            user_message = f"(No relevant documents found in the knowledge base)\n\nQuestion: {question}"

        messages = [SystemMessage(content=RAG_SYSTEM_PROMPT)]
        messages += _history_to_messages(history[-10:])
        messages.append(HumanMessage(content=user_message))

        prompt_text = RAG_SYSTEM_PROMPT + user_message
        input_tokens = count_tokens(prompt_text, model_name)

        response = llm.invoke(messages)
        answer = response.content if hasattr(response, "content") else str(response)
        output_tokens = count_tokens(answer, model_name)

        return answer, {"input": input_tokens, "output": output_tokens}
    except Exception as e:
        logger.error(f"RAG error: {e}")
        return f"Error getting RAG response: {str(e)}", {"input": 0, "output": 0}


def _build_citations(retrieved: List[Tuple[Document, float]]) -> List[dict]:
    """Build citation objects from retrieved chunks."""
    citations = []
    for i, (doc, score) in enumerate(retrieved):
        citations.append({
            "index": i + 1,
            "source": doc.metadata.get("filename", "unknown"),
            "page": doc.metadata.get("page", ""),
            "slide": doc.metadata.get("slide", ""),
            "similarity_score": round(float(score), 4),
            "excerpt": doc.page_content[:300] + ("..." if len(doc.page_content) > 300 else ""),
        })
    return citations


def _history_to_messages(history: List[dict]) -> List:
    """Convert history dicts to LangChain message objects."""
    messages = []
    for msg in history:
        if msg["role"] == "user":
            messages.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            messages.append(AIMessage(content=msg["content"]))
    return messages
