import os
import uuid
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from agent import build_agent

load_dotenv()

app = FastAPI(title="TN College Admission Chat API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Build once and reuse for all requests.
graph, _ = build_agent()
_sessions: dict[str, list] = {}
_pending_queries: dict[str, str] = {}


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    intent: str
    college_filter: str | None
    needs_clarification: bool
    clarification_question: str


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/chat")
def chat_help() -> dict[str, str]:
    return {
        "detail": "Use POST /chat with JSON body: {'message': '...', 'session_id': 'optional'}"
    }


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> dict[str, Any]:
    message = payload.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    session_id = payload.session_id or str(uuid.uuid4())
    history = _sessions.get(session_id, [])
    pending_query = _pending_queries.pop(session_id, None)
    combined_message = message
    if pending_query:
        combined_message = f"{pending_query}\nClarification: {message}".strip()

    history.append(HumanMessage(content=combined_message))

    state = {
        "messages": history,
        "intent": "all",
        "college_filter": None,
        "retrieved_chunks": [],
        "retry_count": 0,
        "needs_clarification": False,
        "clarification_question": "",
        "college_match_confidence": 0.0,
        "synthesized_flow": "",
        "final_answer": "",
    }

    result = graph.invoke(state)
    _sessions[session_id] = result["messages"]

    if result.get("needs_clarification"):
        _pending_queries[session_id] = message

    return {
        "session_id": session_id,
        "answer": result.get("final_answer", ""),
        "intent": result.get("intent", "all"),
        "college_filter": result.get("college_filter"),
        "needs_clarification": bool(result.get("needs_clarification", False)),
        "clarification_question": result.get("clarification_question") or "",
    }


# Serve frontend for local use.
frontend_dir = os.path.join(os.path.dirname(__file__), "frontend")
if os.path.isdir(frontend_dir):
    app.mount("/frontend", StaticFiles(directory=frontend_dir), name="frontend")


@app.get("/")
def root() -> FileResponse:
    index_path = os.path.join(frontend_dir, "index.html")
    if not os.path.exists(index_path):
        raise HTTPException(status_code=404, detail="Frontend not found.")
    return FileResponse(index_path)
