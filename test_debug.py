import logging
import os
import time
import httpx
from dotenv import load_dotenv
from google import genai
from google.genai import types

logging.basicConfig(level=logging.DEBUG)
load_dotenv()

print("Key loaded:", bool(os.getenv("GEMINI_API_KEY")))
print("SDK version:", genai.__version__)

# Test 1: Check raw network speed to Google's API host
start = time.perf_counter()
try:
    r = httpx.get("https://generativelanguage.googleapis.com", timeout=10.0)
    print(f"Network test: HTTP {r.status_code} in {time.perf_counter() - start:.2f}s")
except Exception as e:
    print(f"Network test failed after {time.perf_counter() - start:.2f}s: {type(e).__name__}: {e}")

# Test 2: Call Gemini with a hard 15s timeout and no retries
client = genai.Client(
    http_options=types.HttpOptions(
        timeout=15000,
        retry_options=types.HttpRetryOptions(attempts=1),
    )
)

start = time.perf_counter()
try:
    resp = client.models.generate_content(
        model="gemini-4-hydrogen",
        contents="Say hi in 3 words.",
    )
    print(f"Gemini test ({time.perf_counter() - start:.2f}s): {resp.text}")
except Exception as e:
    print(f"Gemini test failed after {time.perf_counter() - start:.2f}s: {type(e).__name__}: {e}")