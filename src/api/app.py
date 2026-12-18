import json
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from src.agent.agent import MODELS, run_turn, run_turn_stream
from src.agent.logger import log_event
from src.agent.memory import clear_memory, load_last_id


app = FastAPI(title="First Agent API")

# Allow browser frontends (HTML/React on another port) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    reply: str
    model: str
    elapsed_s: float
    tool_calls: list[dict]


@app.get("/health")
def health():
    return {
        "status": "ok",
        "primary_model": MODELS[0],
        "has_memory": load_last_id() is not None,
    }


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    try:
        last_id = load_last_id()
        result = run_turn(req.message, last_id=last_id, verbose=False)
        return ChatResponse(
            reply=result["reply"],
            model=result["model"],
            elapsed_s=result["elapsed_s"],
            tool_calls=result["tool_calls"],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    last_id = load_last_id()

    def event_generator():
        for event in run_turn_stream(req.message, last_id=last_id):
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )

@app.post("/reset")
def reset():
    clear_memory()
    log_event("memory_reset", source="api")
    return {"status": "ok", "message": "Memory cleared."}