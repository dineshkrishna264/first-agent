import json
import os

MEMORY_FILE = "memory.json"


def load_last_id() -> str | None:
    if not os.path.exists(MEMORY_FILE):
        return None

    try:
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("last_id")
    except Exception:
        return None


def save_last_id(last_id: str | None) -> None:
    data = {"last_id": last_id}
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def clear_memory() -> None:
    if os.path.exists(MEMORY_FILE):
        os.remove(MEMORY_FILE)