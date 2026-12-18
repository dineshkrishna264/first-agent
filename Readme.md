# AI Agent

A modular, streaming AI agent built with **Python 3.12**, **FastAPI**, and the **Google GenAI SDK (`v3.11.0`)**. It combines real-time Server-Sent Events (SSE) streaming, autonomous tool calling (including live weather data via Open-Meteo), multi-model fallback, persistent conversation memory, structured JSON logging, and a browser-based chat interface.

---

## Features & Architecture

- **Unified Streaming Loop (`run_turn_stream`)**: Drives live token streaming, multi-step tool execution, and conversation continuation from a single generator—keeping streaming and non-streaming modes consistent with zero duplicated logic.
- **Live Weather Tool (`get_weather`)**: Integrates the keyless [Open-Meteo Geocoding & Forecast APIs](https://open-meteo.com/) using `httpx`. The agent converts city names to coordinates, fetches real-time temperature, feels-like temperature, humidity, wind speed, and WMO weather conditions, and delivers synthesized answers through the FastAPI backend.
- **Safe Tool Execution (`execute_tool`)**: Accumulates streamed tool-call JSON arguments via `delta.arguments` and runs Python tools inside a `try/except` wrapper. Any runtime or argument error is returned directly to the model so it can recover gracefully instead of crashing the turn.
- **Multi-Model Fallback**: Automatically falls back across configured Gemini models (`gemini-3.5-flash-lite` → `gemini-3.1-flash-lite` → `gemini-3.8-flash`) on retryable errors (`503`, `429`, timeouts, or malformed responses).
- **Persistent Session Memory**: Stores Gemini's `previous_interaction_id` in `memory.json`, allowing conversations to resume seamlessly across restarts.
- **Structured JSON Logging**: Logs every turn completion, tool call, fallback event, error, and memory reset to `agent.log` for clear debugging and observability.
- **FastAPI Backend & Static Hosting**: Serves both the REST/SSE endpoints and the web UI directly from `/`—eliminating CORS configuration issues and separate frontend dev servers.
- **Live Markdown Web UI**: Streams tokens into formatted Markdown (headings, bold text, lists, tables, and fenced code blocks) using `marked` and `DOMPurify`, complete with live tool-call badges and a backend health indicator.
- **CLI Mode & Eval Suite**: Includes a native streaming terminal interface and an automated eval script to verify model responses and tool behavior.

---

## Project Structure

```text
First Agent/
├── .env                  # API keys (ignored by Git)
├── .gitignore
├── requirements.txt
├── memory.json           # Auto-created runtime session pointer (ignored by Git)
├── agent.log             # Auto-created JSON event log (ignored by Git)
├── frontend/
│   └── index.html        # Single-file chat UI with live Markdown & tool badges
├── src/
│   ├── __init__.py
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── agent.py      # Orchestrator: run_turn_stream(), execute_tool(), fallback, CLI
│   │   ├── tools.py      # Tool schemas & implementations (incl. Open-Meteo weather)
│   │   ├── memory.py     # load_last_id(), save_last_id(), clear_memory()
│   │   └── logger.py     # Structured JSON event logger
│   └── api/
│       ├── __init__.py
│       └── app.py        # FastAPI server & frontend host
└── tests/
    └── evals.py          # Automated evaluation script
```

---

## Setup

1. **Activate the virtual environment and install dependencies**
   ```powershell
   venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Configure environment variables**
   Create a `.env` file in the project root:
   ```env
   GEMINI_API_KEY=your_api_key_here
   ```
   *(Open-Meteo requires no API key for non-commercial use.)*

---

## Usage

Run all commands from the **`First Agent/`** root directory:

| Task | Command |
| :--- | :--- |
| **Start Web Server & UI** | `fastapi dev src/api/app.py` *(open `http://127.0.0.1:8000/`)* |
| **Run CLI Agent (Streaming)** | `python -m src.agent.agent` |
| **Run Eval Suite** | `python -m tests.evals` |

---

## API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves `frontend/index.html` |
| `GET` | `/health` | Returns backend status, active primary model, and memory state |
| `POST` | `/chat/stream` | Streams SSE events (`token`, `tool_call`, `done`, `error`) |
| `POST` | `/chat` | Non-streaming wrapper around `run_turn_stream()` returning final JSON |
| `POST` | `/reset` | Clears `memory.json` and logs a memory reset event |

---

## Credits

- Weather and geocoding data provided by [Open-Meteo](https://open-meteo.com/) under CC BY 4.0.