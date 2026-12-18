import json
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.agent.logger import log_event
from src.agent.memory import clear_memory, load_last_id, save_last_id
from src.agent.tools import TOOL_DECLARATIONS, TOOLS_MAP
load_dotenv()

client = genai.Client(
    http_options=types.HttpOptions(
        timeout=20000,
        retry_options=types.HttpRetryOptions(attempts=1),
    )
)

MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
]
MAX_STEPS = 5
system_prompt = (
    "You are a helpful AI assistant. Use your tools whenever you need real-time "
    "information or need to inspect files. Keep your answers clear and concise."
)


def is_retryable_error(err_text: str) -> bool:
    err_lower = err_text.lower()
    return (
        "503" in err_text
        or "429" in err_text
        or "service_unavailable" in err_lower
        or "malformed_response" in err_lower
        or "timed out" in err_lower
        or "timeout" in err_lower
    )


def call_gemini(input_data, previous_id):
    last_error = None

    for i, model_name in enumerate(MODELS):
        try:
            interaction = client.interactions.create(
                model=model_name,
                system_instruction=system_prompt,
                input=input_data,
                tools=TOOL_DECLARATIONS,
                previous_interaction_id=previous_id,
                generation_config={"thinking_level": "low"},
            )
            return interaction, model_name
        except Exception as e:
            err_text = str(e)
            if is_retryable_error(err_text):
                last_error = e
                if i + 1 < len(MODELS):
                    next_model = MODELS[i + 1]
                    print(f"  [Fallback] {model_name} unavailable — switching to {next_model}", flush=True)
                    log_event("fallback", failed_model=model_name, next_model=next_model, error=err_text)
                continue
            raise

    raise last_error


def run_turn(user_input: str, last_id: str | None = None, verbose: bool = True) -> dict:
    start = time.perf_counter()

    try:
        interaction, used_model = call_gemini(user_input, last_id)

        steps = 0
        tool_calls_made = []

        while any(s.type == "function_call" for s in interaction.steps):
            if steps >= MAX_STEPS:
                if verbose:
                    print(f"  [Stopped] Reached max tool steps ({MAX_STEPS}).", flush=True)
                log_event("max_steps_reached", max_steps=MAX_STEPS)
                break
            steps += 1

            function_results = []

            for step in interaction.steps:
                if step.type == "function_call":
                    tool_name = step.name
                    tool_args = step.arguments or {}
                    tool_calls_made.append({"tool": tool_name, "args": tool_args})

                    if verbose:
                        print(f"  [Tool Call {steps}/{MAX_STEPS}] {tool_name}({tool_args})", flush=True)

                    fn = TOOLS_MAP.get(tool_name)
                    if fn is None:
                        result = f"Error: unknown tool '{tool_name}'"
                    else:
                        result = fn(**tool_args)

                    if verbose:
                        print(f"  [Tool Result] {result[:120]}{'...' if len(result) > 120 else ''}", flush=True)
                    log_event("tool_call", step=steps, tool=tool_name, args=tool_args)

                    function_results.append({
                        "type": "function_result",
                        "name": tool_name,
                        "call_id": step.id,
                        "result": [{"type": "text", "text": json.dumps(result)}],
                    })

            interaction, used_model = call_gemini(function_results, interaction.id)

        elapsed = round(time.perf_counter() - start, 2)
        new_last_id = interaction.id
        save_last_id(new_last_id)
        log_event("turn_complete", model=used_model, elapsed_s=elapsed, tool_steps=steps)

        return {
            "reply": interaction.output_text,
            "model": used_model,
            "elapsed_s": elapsed,
            "tool_calls": tool_calls_made,
            "last_id": new_last_id,
        }

    except Exception as e:
        elapsed = round(time.perf_counter() - start, 2)
        log_event("error", elapsed_s=elapsed, error=str(e))
        raise


def run_turn_stream(user_input: str, last_id: str | None = None):
    start = time.perf_counter()
    current_input = user_input
    previous_id = last_id
    steps = 0
    used_model = MODELS[0]

    try:
        while True:
            last_error = None
            stream_succeeded = False

            for i, model_name in enumerate(MODELS):
                try:
                    stream = client.interactions.create(
                        model=model_name,
                        system_instruction=system_prompt,
                        input=current_input,
                        tools=TOOL_DECLARATIONS,
                        previous_interaction_id=previous_id,
                        generation_config={"thinking_level": "low"},
                        stream=True,
                    )

                    pending_calls = {}
                    current_interaction_id = None
                    used_model = model_name

                    for event in stream:
                        event_type = getattr(event, "event_type", None)

                        # Capture the interaction ID for memory / next tool step
                        if hasattr(event, "interaction") and event.interaction:
                            current_interaction_id = event.interaction.id

                        # Track when a function_call step starts
                        if event_type == "step.start":
                            step = getattr(event, "step", None)
                            if step and getattr(step, "type", None) == "function_call":
                                idx = getattr(event, "index", len(pending_calls))
                                pending_calls[idx] = {
                                    "id": step.id,
                                    "name": step.name,
                                    "args_str": "",
                                }

                        # Handle streamed text tokens AND streamed tool argument JSON
                        elif event_type == "step.delta":
                            delta = getattr(event, "delta", None)
                            if not delta:
                                continue
                            delta_type = getattr(delta, "type", None)

                            if delta_type == "text" and delta.text:
                                yield {"type": "token", "text": delta.text}
                            elif delta_type == "arguments_delta":
                                idx = getattr(event, "index", None)
                                if idx in pending_calls and delta.arguments:
                                    pending_calls[idx]["args_str"] += delta.arguments

                    stream_succeeded = True
                    break

                except Exception as e:
                    err_text = str(e)
                    if is_retryable_error(err_text):
                        last_error = e
                        if i + 1 < len(MODELS):
                            log_event("fallback", failed_model=model_name, next_model=MODELS[i + 1], error=err_text)
                        continue
                    raise

            if not stream_succeeded:
                raise last_error

            # If Gemini didn't call any tools, we're done!
            if not pending_calls:
                elapsed = round(time.perf_counter() - start, 2)
                if current_interaction_id:
                    save_last_id(current_interaction_id)
                log_event("turn_complete", model=used_model, elapsed_s=elapsed, tool_steps=steps, stream=True)
                yield {
                    "type": "done",
                    "model": used_model,
                    "elapsed_s": elapsed,
                    "last_id": current_interaction_id,
                }
                return

            # Safety stop if the model keeps calling tools
            if steps >= MAX_STEPS:
                log_event("max_steps_reached", max_steps=MAX_STEPS, stream=True)
                yield {"type": "error", "message": f"Reached max tool steps ({MAX_STEPS})."}
                return

            steps += 1
            function_results = []

            for call in pending_calls.values():
                tool_name = call["name"]
                tool_args = json.loads(call["args_str"]) if call["args_str"].strip() else {}
                yield {"type": "tool_call", "tool": tool_name, "args": tool_args}

                fn = TOOLS_MAP.get(tool_name)
                result = f"Error: unknown tool '{tool_name}'" if fn is None else fn(**tool_args)
                log_event("tool_call", step=steps, tool=tool_name, args=tool_args, stream=True)

                function_results.append({
                    "type": "function_result",
                    "name": tool_name,
                    "call_id": call["id"],
                    "result": [{"type": "text", "text": json.dumps(result)}],
                })

            current_input = function_results
            previous_id = current_interaction_id

    except Exception as e:
        elapsed = round(time.perf_counter() - start, 2)
        log_event("error", elapsed_s=elapsed, error=str(e), stream=True)
        yield {"type": "error", "message": str(e)}


def main():
    last_id = load_last_id()
    print(f"Agent ready | Active model: {MODELS[0]}")
    print("Memory:", "Resumed previous conversation." if last_id else "Starting fresh.")
    print("Type 'reset' to clear memory, or 'quit' to exit.\n")

    while True:
        user_input = input("You: ")
        command = user_input.strip().lower()

        if command == "quit":
            print("Goodbye!")
            break

        if command == "reset":
            clear_memory()
            last_id = None
            log_event("memory_reset")
            print("Memory cleared! Starting a fresh conversation.\n")
            continue

        print("Agent is thinking...", flush=True)

        try:
            result = run_turn(user_input, last_id=last_id, verbose=True)
            last_id = result["last_id"]
            print(f"\nAgent [{result['model']}] ({result['elapsed_s']:.2f}s): {result['reply']}\n")
        except Exception as e:
            print(f"\nError: {e}\n")


if __name__ == "__main__":
    main()