import os
from datetime import datetime
import httpx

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

WMO_CODES = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Slight snow",
    73: "Moderate snow",
    75: "Heavy snow",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    95: "Thunderstorm",
}


def get_weather(city: str) -> dict:
    """Fetch current weather for a city using the Open-Meteo API."""
    with httpx.Client(timeout=10.0) as client:
        # Step 1: Geocoding (city name -> lat/lon)
        geo_res = client.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1, "language": "en", "format": "json"},
        )
        geo_res.raise_for_status()
        geo_data = geo_res.json()

        results = geo_data.get("results")
        if not results:
            return {"error": f"City '{city}' not found."}

        place = results[0]
        lat, lon = place["latitude"], place["longitude"]

        # Step 2: Current weather lookup
        weather_res = client.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m",
                "timezone": "auto",
            },
        )
        weather_res.raise_for_status()
        current = weather_res.json().get("current", {})

    code = current.get("weather_code")
    return {
        "location": f"{place.get('name')}, {place.get('country', '')}".strip(", "),
        "condition": WMO_CODES.get(code, f"Weather code {code}"),
        "temperature_c": current.get("temperature_2m"),
        "feels_like_c": current.get("apparent_temperature"),
        "humidity_pct": current.get("relative_humidity_2m"),
        "wind_speed_kmh": current.get("wind_speed_10m"),
    }

TOOLS_MAP = {
    "get_current_time": get_current_time,
    "list_files": list_files,
    "read_file": read_file,
    "get_weather": get_weather,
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
    {
        "type": "function",
        "name": "get_weather",
        "description": "Get the current live weather (temperature, condition, humidity, wind speed) for a given city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "The city name, e.g. 'Visakhapatnam', 'Hyderabad', or 'London'.",
                }
            },
            "required": ["city"],
        },
    },
]