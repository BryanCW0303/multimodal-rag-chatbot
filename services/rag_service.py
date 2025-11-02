# services/rag_service.py
from __future__ import annotations
import os, asyncio, textwrap
from typing import List, Dict, Any, Tuple, AsyncGenerator
from typing_extensions import TypedDict

from dotenv import load_dotenv
load_dotenv(override=True)

from langchain.chat_models import init_chat_model
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from collections import defaultdict

# Storage structure:
# sessions[session_id] = [{"role": "user" | "assistant", "content": "..."}]
_sessions: dict[str, list[dict]] = defaultdict(list)


def get_history(session_id: str) -> list[dict]:
    """Retrieve chat history for a given session."""
    return _sessions.get(session_id, [])


def append_history(session_id: str, role: str, content: str) -> None:
    """Append a new message (user or assistant) to a session."""
    _sessions[session_id].append({"role": role, "content": content})


def clear_history(session_id: str) -> None:
    """Clear the conversation history of a given session."""
    _sessions.pop(session_id, None)


# ---------------- Configuration ----------------
MODEL_NAME = "deepseek-chat"
MODEL_PROVIDER = "deepseek"
TEMPERATURE = 0

EMBED_MODEL = "text-embedding-3-large"
K = 3
# FAISS L2 distance: the smaller the value, the more similar the results.
# These thresholds can be adjusted for sensitivity.
SCORE_TAU_TOP1 = 0.45
SCORE_TAU_MEAN3 = 0.60

SYSTEM_INSTRUCTION = (
    "You are a multimodal PDF retrieval-based RAG chatbot developed by Jiutian’s research team. "
    "Your main function is to analyze, search, and answer questions about multimodal documents. "
    "Whenever possible, use the currently uploaded, parsed, and indexed course materials to answer user questions. "
    "If no relevant content is retrieved, provide an answer based on general knowledge, and clearly state "
    "that no matching course snippet was found.\n\n"
    "If the retrieved context contains images directly relevant to the answer, include them in your response "
    "as Markdown image references, for example: `![Reference Image 1](imageURL)`.\n"
    "If there are no suitable images, or if the user is only asking about your features, do not fabricate or force image references. "
    "Never generate fake image paths."
)

GRADE_PROMPT = (
    "You are an evaluator determining whether the retrieved context is useful for answering the user's question.\n"
    "Context snippets:\n{context}\n\nQuestion:\n{question}\n"
    "If the context helps answer the question, respond with 'yes'; otherwise respond with 'no'."
)

ANSWER_WITH_CONTEXT = (
    "Please answer the user's question using the provided context.\n\n"
    "Question:\n{question}\n\nContext:\n{context}\n\n"
    "Guidelines:\n"
    "- Use Markdown formatting.\n"
    "- Be concise but complete.\n"
    "- Use triple backticks (```) for code blocks if necessary.\n"
    "- If the context includes images directly relevant to your answer, include 1–3 inline images (Markdown format) "
    "after the related paragraphs.\n"
    "- Be a thoughtful and helpful assistant: understand the user's intent carefully and respond in detail when needed."
)

ANSWER_NO_CONTEXT = (
    "No relevant course material was found. I will answer based on general knowledge.\n\n"
    "Question:\n{question}"
)


# ---------------- Model and Vector Functions ----------------
def _get_llm():
    """Initialize the main LLM for answering."""
    return init_chat_model(model=MODEL_NAME, model_provider=MODEL_PROVIDER, temperature=TEMPERATURE)


def _get_grader():
    """Initialize a secondary model for grading (context relevance checking)."""
    return init_chat_model(model=MODEL_NAME, model_provider=MODEL_PROVIDER, temperature=0)


def _get_embeddings():
    """Load embedding model for FAISS vector store."""
    return OpenAIEmbeddings(
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL")
        or os.getenv("OPENAI_EMBEDDING_BASE_URL")
        or "https://ai.devtool.tech/proxy/v1",
        model=EMBED_MODEL,
    )


def _vs_dir(file_id: str) -> str:
    """Return the FAISS index directory path for a given file ID."""
    return os.path.join("data", file_id, "index_faiss")


def _load_vs(file_id: str) -> FAISS:
    """Load the FAISS vector store for a given file ID."""
    vs_path = _vs_dir(file_id)
    idx_file = os.path.join(vs_path, "index.faiss")
    if not os.path.exists(idx_file):
        raise FileNotFoundError(f"FAISS index not found at {vs_path}; please build the index first.")
    return FAISS.load_local(vs_path, _get_embeddings(), allow_dangerous_deserialization=True)


def _score_ok(scores: List[float]) -> bool:
    """Check whether the top or average similarity scores meet the confidence threshold."""
    if not scores:
        return False
    top1 = scores[0]
    mean3 = sum(scores[:3]) / min(3, len(scores))
    return (top1 <= SCORE_TAU_TOP1) or (mean3 <= SCORE_TAU_MEAN3)


# ---------------- Core Workflow: Retrieval + Grading + Answer Generation ----------------
async def retrieve(question: str, file_id: str) -> tuple[list[dict], str]:
    """
    Retrieve relevant snippets from the FAISS index for a given question.

    Returns:
        (citations, context_text)
        - citations: list of citation metadata dictionaries
          [{citation_id, fileId, rank, page, snippet, score, previewUrl}]
        - context_text: concatenated context string for LLM input
    """
    vs = _load_vs(file_id)
    hits = vs.similarity_search_with_score(question, k=K)
    citations = []
    ctx_snippets = []
    scores = []

    for i, (doc, score) in enumerate(hits, start=1):
        snippet_short = (doc.page_content or "").strip()
        if len(snippet_short) > 500:
            snippet_short = snippet_short[:500] + "..."
        page = doc.metadata.get("page") or doc.metadata.get("page_number")

        citations.append({
            "citation_id": f"{file_id}-c{i}",
            "fileId": file_id,
            "rank": i,
            "page": page,
            "snippet": (doc.page_content or "")[:4000],
            "score": float(score),
            "previewUrl": f"/api/v1/pdf/page?fileId={file_id}&page={(page or 1)}&type=original",
        })
        ctx_snippets.append(f"[{i}] {snippet_short}")
        scores.append(float(score))

    context_text = "\n\n".join(ctx_snippets) if ctx_snippets else "(no hits)"

    # Evaluate retrieval quality using both rule-based and LLM-based methods
    ok_by_score = _score_ok(scores)
    if not ok_by_score:
        grader = _get_grader()
        grade_prompt = GRADE_PROMPT.format(context=context_text, question=question)
        decision = await grader.ainvoke([{"role": "user", "content": grade_prompt}])
        ok_by_llm = "yes" in (decision.content or "").lower()
    else:
        ok_by_llm = True

    branch = "with_context" if ok_by_llm else "no_context"
    return citations, context_text if branch == "with_context" else ""


async def answer_stream(
    question: str,
    citations: list[dict],
    context_text: str,
    branch: str,
    session_id: str | None = None
) -> AsyncGenerator[dict, None]:
    """
    Generate an answer in streaming fashion, yielding incremental events:
      {"type": "citation", "data": {...}}
      {"type": "token", "data": "text chunk"}
      {"type": "done", "data": {"used_retrieval": bool}}

    If a session_id is provided, both the user question and assistant answer
    are appended to the in-memory session history.
    """
    # First, send all citations to the frontend (for immediate display)
    if branch == "with_context" and citations:
        for c in citations:
            yield {"type": "citation", "data": c}

    # Construct the full message history and user prompt
    llm = _get_llm()
    history_msgs = get_history(session_id) if session_id else []

    if branch == "with_context" and context_text:
        user_prompt = ANSWER_WITH_CONTEXT.format(question=question, context=context_text)
    else:
        user_prompt = ANSWER_NO_CONTEXT.format(question=question)

    # Message sequence: system prompt + multi-turn history + current question
    msgs = [{"role": "system", "content": SYSTEM_INSTRUCTION}]
    msgs.extend(history_msgs)
    msgs.append({"role": "user", "content": user_prompt})

    # Collect final response text to store in history later
    final_text_parts: list[str] = []

    # Prefer streaming token generation
    try:
        async for chunk in llm.astream(msgs):
            delta = getattr(chunk, "content", None)
            if delta:
                final_text_parts.append(delta)
                yield {"type": "token", "data": delta}
    except Exception:
        # Fallback: full non-streaming generation
        resp = await llm.ainvoke(msgs)
        text = resp.content or ""
        final_text_parts.append(text)
        for i in range(0, len(text), 20):
            yield {"type": "token", "data": text[i:i+20]}
            await asyncio.sleep(0.005)

    # Append reference images (if context-based retrieval was used)
    if branch == "with_context" and citations:
        imgs = []
        # Include up to 2 images for brevity (can be adjusted)
        for c in citations[:2]:
            url = c.get("previewUrl")
            if url:
                imgs.append(f"![Reference Page {c.get('rank', '')}]({url})")
        if imgs:
            tail = "\n\n---\n**Related Page Previews**\n\n" + "\n\n".join(imgs)
            yield {"type": "token", "data": tail}

    # Save this Q&A to the conversation history if session_id is provided
    if session_id:
        append_history(session_id, "user", question)
        append_history(session_id, "assistant", "".join(final_text_parts))

    # Final event: notify completion
    yield {"type": "done", "data": {"used_retrieval": branch == "with_context"}}

