import os
from datetime import datetime


def get_current_time() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def list_files(folder: str = ".") -> str:
    try:
        items = os.listdir(folder)
        return ", ".join(items) if items else "(empty folder)"
    except Exception as e:
        return f"Error reading folder: {e}"


def read_file(file_path: str) -> str:
    # Block reading secret files like .env
    if os.path.basename(file_path) == ".env":
        return "Error: Access to .env is blocked for security."

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read(4000)
        return content if content else "(empty file)"
    except Exception as e:
        return f"Error reading file: {e}"


TOOLS_MAP = {
    "get_current_time": get_current_time,
    "list_files": list_files,
    "read_file": read_file,
}

TOOL_DECLARATIONS = [
    {
        "type": "function",
        "name": "get_current_time",
        "description": "Returns the user's current local date and time.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "type": "function",
        "name": "list_files",
        "description": "Lists the names of files and folders inside a directory.",
        "parameters": {
            "type": "object",
            "properties": {
                "folder": {
                    "type": "string",
                    "description": "Folder path to inspect. Defaults to '.' (current folder).",
                }
            },
        },
    },
    {
        "type": "function",
        "name": "read_file",
        "description": "Reads the text content of a file (up to 4,000 characters).",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Path to the file to read, e.g. 'agent.py'.",
                }
            },
            "required": ["file_path"],
        },
    },
]