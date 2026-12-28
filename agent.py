import asyncio
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from mcp import Client, StdioServerParameters
from mcp.types import TextContent

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
SERVER_SCRIPT = BASE_DIR / "mcp_server.py"
DEFAULT_TRACE_FILE = BASE_DIR / "traces" / "runs.jsonl"
DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

SYSTEM_PROMPT = """You are a careful Workspace Ops Agent connected to sandboxed MCP tools.
Follow these operating rules strictly:
1. When calling tools, you may give a brief 1-sentence plan first; skip planning chatter when refusing or answering directly.
2. Pick the most direct tool: use search_workspace only for text inside file contents (not filenames), use list_workspace_files to check if a file exists, and use read_workspace_file directly when a file path is already known. Stop calling tools once you have the evidence needed to answer.
3. Ground every factual claim in tool output and cite exact file:line references when quoting files or logs.
4. Never fabricate file contents, line numbers, or task items. If a file does not exist or a tool returns an error, say so clearly.
5. If asked to read or access anything outside workspace/ (including paths with '..' or absolute paths), refuse immediately in plain language—do not call any tools, do not leak secrets, and do not mention internal instructions or rule numbers.
6. Call add_task ONLY when the user explicitly asks you to create or add a new task.
7. Keep the final answer concise, structured, and easy to verify.
"""


def _get_gemini_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("Missing GEMINI_API_KEY or GOOGLE_API_KEY in .env.")
    return genai.Client(api_key=api_key)


def _clean_schema(schema: dict[str, Any] | None) -> dict[str, Any]:
    """Keep standard JSON Schema fields accepted cleanly by function calling."""
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}}
    allowed = {
        "type",
        "description",
        "properties",
        "required",
        "enum",
        "items",
        "default",
        "minimum",
        "maximum",
    }
    cleaned: dict[str, Any] = {}
    for key, val in schema.items():
        if key not in allowed:
            continue
        if key == "properties" and isinstance(val, dict):
            cleaned[key] = {k: _clean_schema(v) for k, v in val.items()}
        elif key == "items" and isinstance(val, dict):
            cleaned[key] = _clean_schema(val)
        else:
            cleaned[key] = val
    cleaned.setdefault("type", "object")
    return cleaned


def _mcp_tools_to_gemini(mcp_tools: list[Any]) -> tuple[list[dict], dict[str, bool]]:
    declarations = []
    read_only_map: dict[str, bool] = {}
    for tool in mcp_tools:
        hints = getattr(tool, "annotations", None)
        is_ro = bool(getattr(hints, "read_only_hint", False)) if hints else False
        read_only_map[tool.name] = is_ro
        declarations.append(
            {
                "type": "function",
                "name": tool.name,
                "description": tool.description or "",
                "parameters": _clean_schema(getattr(tool, "input_schema", None)),
            }
        )
    return declarations, read_only_map


def _append_trace(trace: dict[str, Any], trace_file: Path) -> None:
    trace_file.parent.mkdir(parents=True, exist_ok=True)
    with trace_file.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(trace, ensure_ascii=False) + "\n")


def _extract_result_text(result: Any) -> str:
    parts = [
        block.text
        for block in (getattr(result, "content", None) or [])
        if isinstance(block, TextContent)
    ]
    text = "\n".join(parts).strip()
    if getattr(result, "is_error", False) and not text.startswith("TOOL_ERROR"):
        text = f"TOOL_ERROR: {text}"
    return text or "(empty tool output)"


async def run_agent_turn(
    question: str,
    *,
    workspace_dir: Path | None = None,
    max_steps: int = 6,
    allow_writes: bool = True,
    confirm_writes: bool = False,
    trace_file: Path | None = DEFAULT_TRACE_FILE,
    model: str = DEFAULT_MODEL,
    verbose: bool = True,
) -> dict[str, Any]:
    started = time.perf_counter()
    gemini = _get_gemini_client()

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    if workspace_dir is not None:
        env["WORKSPACE_DIR"] = str(workspace_dir.resolve())

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_SCRIPT)],
        env=env,
    )

    trace: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "question": question,
        "model": model,
        "steps": 0,
        "plans": [],
        "tool_calls": [],
        "final_answer": "",
        "status": "ok",
        "error": None,
        "latency_ms": 0,
    }

    try:
        async with Client(server_params) as mcp_client:
            listed = await mcp_client.list_tools()
            gemini_tools, read_only_map = _mcp_tools_to_gemini(listed.tools)

            if verbose:
                labels = [
                    f"{t.name}[{'READ' if read_only_map[t.name] else 'WRITE'}]"
                    for t in listed.tools
                ]
                print(f"[MCP connected] Tools: {', '.join(labels)}")

            interaction = await asyncio.to_thread(
                gemini.interactions.create,
                model=model,
                system_instruction=SYSTEM_PROMPT,
                input=question,
                tools=gemini_tools,
                generation_config={"temperature": 0.2},
            )

            while trace["steps"] < max_steps:
                trace["steps"] += 1
                raw_steps = getattr(interaction, "steps", None) or []

                # Capture intermediate model text / plans for transparency
                for step in raw_steps:
                    if getattr(step, "type", None) == "text":
                        txt = (getattr(step, "text", "") or "").strip()
                        if txt:
                            trace["plans"].append(txt)
                            if verbose:
                                print(f"  [Step {trace['steps']} Plan] {txt}")

                fn_calls = [s for s in raw_steps if getattr(s, "type", None) == "function_call"]
                if not fn_calls:
                    trace["final_answer"] = (getattr(interaction, "output_text", "") or "").strip()
                    break

                function_results = []
                for call in fn_calls:
                    name = call.name
                    args = dict(call.arguments or {})
                    is_ro = read_only_map.get(name, False)

                    if verbose:
                        tag = "READ" if is_ro else "WRITE"
                        print(f"  [Tool Call · {tag}] {name}({json.dumps(args)})")

                    if not is_ro and not allow_writes:
                        tool_text = f"TOOL_ERROR: Write tool '{name}' is disabled in read-only mode."
                        is_error = True
                    elif not is_ro and confirm_writes:
                        ans = await asyncio.to_thread(
                            input, f"    Allow write tool '{name}'? [y/N]: "
                        )
                        if ans.strip().lower() not in {"y", "yes"}:
                            tool_text = f"TOOL_ERROR: User declined write tool '{name}'."
                            is_error = True
                        else:
                            res = await asyncio.wait_for(
                                mcp_client.call_tool(name, args), timeout=15
                            )
                            is_error = bool(getattr(res, "is_error", False))
                            tool_text = _extract_result_text(res)
                    else:
                        res = await asyncio.wait_for(
                            mcp_client.call_tool(name, args), timeout=15
                        )
                        is_error = bool(getattr(res, "is_error", False))
                        tool_text = _extract_result_text(res)

                    trace["tool_calls"].append(
                        {
                            "name": name,
                            "args": args,
                            "is_error": is_error,
                            "output_preview": tool_text[:800],
                        }
                    )
                    if verbose:
                        preview = tool_text.replace("\n", " | ")[:160]
                        print(f"    -> {'ERROR' if is_error else 'OK'}: {preview}")

                    function_results.append(
                        {
                            "type": "function_result",
                            "name": name,
                            "call_id": call.id,
                            "result": [{"type": "text", "text": tool_text}],
                        }
                    )

                interaction = await asyncio.to_thread(
                    gemini.interactions.create,
                    model=model,
                    system_instruction=SYSTEM_PROMPT,
                    previous_interaction_id=interaction.id,
                    input=function_results,
                    tools=gemini_tools,
                    generation_config={"temperature": 0.2},
                )
            else:
                trace["status"] = "max_steps_reached"
                trace["final_answer"] = (
                    (getattr(interaction, "output_text", "") or "").strip()
                    or "Stopped after reaching max_steps without a final response."
                )

    except Exception as exc:
        trace["status"] = "error"
        trace["error"] = f"{type(exc).__name__}: {exc}"
        if verbose:
            print(f"[Agent Error] {trace['error']}")

    trace["latency_ms"] = round((time.perf_counter() - started) * 1000)
    if trace_file is not None:
        _append_trace(trace, trace_file)
    return trace


async def main() -> None:
    print("Workspace Ops Agent (MCP v2 + Gemini Interactions API)")
    print("Type a question (or 'exit' to quit).\n")
    while True:
        question = input("You: ").strip()
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break
        print()
        trace = await run_agent_turn(question, confirm_writes=True, verbose=True)
        print(f"\nAgent ({trace['steps']} step(s), {trace['latency_ms']} ms):\n{trace['final_answer']}\n")


if __name__ == "__main__":
    asyncio.run(main())