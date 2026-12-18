import json
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from src.agent.agent import MODELS, run_turn_stream
from src.agent.logger import log_event
from src.agent.memory import clear_memory, load_last_id

app = FastAPI(title="First Agent API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Points to First Agent/frontend/index.html relative to src/api/app.py
FRONTEND_PATH = Path(__file__).resolve().parent.parent.parent / "frontend" / "index.html"


class ChatRequest(BaseModel):
    message: str


@app.get("/")
def serve_frontend():
    if not FRONTEND_PATH.exists():
        raise HTTPException(status_code=404, detail="frontend/index.html not found")
    return FileResponse(FRONTEND_PATH)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "primary_model": MODELS[0],
        "has_memory": load_last_id() is not None,
    }


@app.post("/chat")
def chat(req: ChatRequest):
    last_id = load_last_id()
    tokens = []
    tool_calls = []
    done_event = {}

    for event in run_turn_stream(req.message, last_id=last_id):
        if event["type"] == "token":
            tokens.append(event["text"])
        elif event["type"] == "tool_call":
            tool_calls.append({"tool": event["tool"], "args": event["args"]})
        elif event["type"] == "done":
            done_event = event
        elif event["type"] == "error":
            raise HTTPException(status_code=500, detail=event["message"])

    return {
        "reply": "".join(tokens),
        "model": done_event.get("model"),
        "elapsed_s": done_event.get("elapsed_s"),
        "tool_calls": tool_calls,
        "last_id": done_event.get("last_id"),
    }


@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    last_id = load_last_id()

    def event_generator():
        for event in run_turn_stream(req.message, last_id=last_id):
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/reset")
def reset():
    clear_memory()
    log_event("memory_reset")
    return {"status": "ok", "message": "Memory cleared."}