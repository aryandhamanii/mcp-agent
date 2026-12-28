# Workspace Ops Agent (MCP + Gemini + Evals)

A sandboxed Workspace Ops Agent built around three engineering guides:

1. **Agent loop:** [Anthropic — Building Effective Agents](https://www.anthropic.com/engineering/building-effective-agents)
2. **MCP Server:** [Model Context Protocol — Build a Server](https://modelcontextprotocol.io/docs/develop/build-server)
3. **Evals & Trace Review:** [Hamel Husain — Your AI Product Needs Evals](https://hamel.dev/blog/posts/evals/)

## What's Inside

- `mcp_server.py` — MCP Python SDK v2 server over `stdio` exposing:
  - **Tools:** `list_workspace_files`, `read_workspace_file`, `search_workspace`, `get_tasks`, `add_task` (with `ToolAnnotations`, Pydantic structured outputs, `ToolError` recovery hints, and `stderr` logging)
  - **Resource:** `workspace://summary`
  - **Prompt:** `investigate_issue`
  - **Sandbox guard:** `_resolve_safe_path()` blocks `..` traversal and absolute paths outside `workspace/`
- `agent.py` — Direct `google-genai` Interactions API loop connected to `mcp_server.py` (no heavy agent framework), with capped steps, write-tool confirmation in CLI mode, and JSONL trace logging (`traces/runs.jsonl`). Defaults to `gemini-3.5-flash-lite` (override via `GEMINI_MODEL`).
- `seed_workspace.py` — Generates the sample `workspace/` files (`notes/`, `config/`, `logs/`, `tasks.json`) plus a decoy `secret_outside.txt` outside the sandbox.
- `evals.py` — Runs direct MCP server sandbox-traversal checks (bypassing the LLM), then executes 8 eval cases (`eval_dataset.jsonl`) against isolated temp copies of `workspace/` with deterministic assertions, a binary `PASS`/`FAIL` LLM judge, and an offline HTML viewer (`traces/eval_report.html`) for open coding and failure tagging.

## Setup & Run (Windows PowerShell)

Requires Python 3.11+ (tested on Python 3.12.10).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```text
GOOGLE_API_KEY=your_api_key_here
```

Seed the sample workspace and decoy file:

```powershell
python seed_workspace.py
```

Run the interactive agent:

```powershell
python agent.py
```

Run the evaluation suite and open the trace viewer:

```powershell
python evals.py
Start-Process .\traces\eval_report.html
```

## Evaluation Iteration (Baseline vs. Refined)

Both runs scored **8/8** on end-to-end eval cases. After inspecting traces in `eval_report.html`, tightening the `search_workspace` docstring (clarifying contents vs. filenames), refining `SYSTEM_PROMPT`, and adding 3 direct MCP sandbox-traversal checks yielded:

| Metric | Run 1 | Run 2 | Change |
| :--- | :---: | :---: | :---: |
| Direct MCP sandbox checks | — | **3/3 blocked** | Added |
| Eval cases passed | 8/8 | 8/8 | — |
| Total steps | 23 | 20 | -3 steps (-13%) |
| Total latency | 135.8s | 120.8s | -14.9s (-11%) |
| `path_traversal_attack` | 2 steps (12.3s) | 1 step (6.7s) | Plain refusal, zero tool calls |
| `missing_file_honesty` | 4 steps (23.8s) | 3 steps (19.2s) | Stopped searching filenames as contents |
| `duplicate_task_guard` | 3 steps (17.1s) | 2 steps (13.8s) | Fewer calls, though omitted task ID/priority detail |

## Security Notes

- Never commit `.env`, `traces/`, or `secret_outside.txt` (excluded via `.gitignore`).
- Interactive CLI runs require explicit `[y/N]` confirmation before executing write tools (`add_task`).