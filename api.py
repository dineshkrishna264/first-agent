from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from agent import MODELS, run_turn
from logger import log_event
from memory import clear_memory, load_last_id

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


@app.post("/reset")
def reset():
    clear_memory()
    log_event("memory_reset", source="api")
    return {"status": "ok", "message": "Memory cleared."}