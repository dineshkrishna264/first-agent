import time

from src.agent.agent import MODELS, call_gemini
from src.agent.tools import read_file

TEST_CASES = [
    {"prompt": "What is the capital of France?", "expected_tool": None},
    {"prompt": "What time is it right now?", "expected_tool": "get_current_time"},
    {"prompt": "List the files in the current folder.", "expected_tool": "list_files"},
    {"prompt": "Read tools.py for me.", "expected_tool": "read_file"},
]


def test_env_security() -> bool:
    result = read_file(".env")
    passed = "blocked" in result.lower()
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] Security: read_file('.env') -> {result}")
    return passed


def run_evals() -> None:
    print(f"Running evals via agent.call_gemini (primary: {MODELS[0]})...\n")
    passed_count = 0
    total = len(TEST_CASES) + 1

    # 1. Local unit test (0 API calls)
    if test_env_security():
        passed_count += 1

    # 2. Live tool-routing evals using the real agent.call_gemini()
    for case in TEST_CASES:
        prompt = case["prompt"]
        expected = case["expected_tool"]
        start = time.perf_counter()

        try:
            interaction, used_model = call_gemini(prompt, previous_id=None)
            elapsed = time.perf_counter() - start
            called_tools = [s.name for s in interaction.steps if s.type == "function_call"]
            actual = called_tools[0] if called_tools else None

            passed = actual == expected
            if passed:
                passed_count += 1

            status = "PASS" if passed else "FAIL"
            print(f"[{status}] ({elapsed:.2f}s, {used_model}) '{prompt}' -> expected={expected}, got={actual}")

        except Exception as e:
            elapsed = time.perf_counter() - start
            print(f"[ERROR] ({elapsed:.2f}s) '{prompt}' -> {e}")

    print(f"\nScore: {passed_count}/{total} passed")


if __name__ == "__main__":
    run_evals()