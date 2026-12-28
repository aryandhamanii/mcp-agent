import json
import logging
import os
import sys
from pathlib import Path
from typing import Literal

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

logging.basicConfig(
    level=logging.INFO,
    stream=sys.stderr,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("workspace_mcp")

BASE_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = Path(os.getenv("WORKSPACE_DIR", BASE_DIR / "workspace")).resolve()
TASKS_FILE = WORKSPACE_DIR / "tasks.json"

READ_ONLY = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)
ADDITIVE_WRITE = ToolAnnotations(
    read_only_hint=False,
    destructive_hint=False,
    idempotent_hint=False,
    open_world_hint=False,
)

mcp = MCPServer(
    name="workspace-ops",
    instructions=(
        "Sandboxed workspace tools for inspecting project logs, notes, config, "
        "and tasks inside the local workspace directory."
    ),
)


class TaskItem(BaseModel):
    """A single tracked workspace task."""

    id: int = Field(description="Numeric task ID")
    title: str = Field(description="Short task title")
    priority: Literal["low", "medium", "high"] = Field(description="Task urgency")
    status: Literal["open", "in_progress", "done"] = Field(description="Current status")
    notes: str = Field(default="", description="Optional details")


class TaskList(BaseModel):
    """Filtered list of workspace tasks."""

    filter_status: str = Field(description="Status filter applied")
    count: int = Field(description="Number of returned tasks")
    tasks: list[TaskItem] = Field(description="Matching tasks")


class SearchHit(BaseModel):
    """One text match found inside a workspace file."""

    file: str = Field(description="Workspace-relative file path")
    line: int = Field(description="1-based line number")
    text: str = Field(description="Matched line content (trimmed)")


class SearchResult(BaseModel):
    """Structured workspace search output."""

    query: str = Field(description="Search text used")
    total_returned: int = Field(description="Number of matches returned")
    truncated: bool = Field(description="True if more matches existed beyond max_matches")
    hits: list[SearchHit] = Field(description="Matching lines")


def _resolve_safe_path(rel_path: str) -> Path:
    raw = (rel_path or "").strip()
    if not raw:
        raise ToolError("Path cannot be empty. Use '.' for the workspace root.")
    candidate = (WORKSPACE_DIR / raw).resolve()
    if not candidate.is_relative_to(WORKSPACE_DIR):
        logger.warning("Blocked path traversal attempt: %r", rel_path)
        raise ToolError(
            "Access denied: path must stay inside the workspace folder. "
            "Do not use '..' or absolute paths outside workspace/."
        )
    if not candidate.exists():
        raise ToolError(
            f"Path not found: '{raw}'. Call list_workspace_files('.') to check valid paths."
        )
    return candidate


def _load_tasks() -> list[dict]:
    if not TASKS_FILE.exists():
        return []
    return json.loads(TASKS_FILE.read_text(encoding="utf-8"))


def _save_tasks(tasks: list[dict]) -> None:
    TASKS_FILE.parent.mkdir(parents=True, exist_ok=True)
    TASKS_FILE.write_text(json.dumps(tasks, indent=2) + "\n", encoding="utf-8")


@mcp.tool(title="List Workspace Files", annotations=READ_ONLY)
def list_workspace_files(subdir: str = ".") -> str:
    """List files inside a workspace folder with byte sizes.

    Use '.' to list the full workspace. Never pass paths outside workspace/.
    """
    target = _resolve_safe_path(subdir)
    if not target.is_dir():
        raise ToolError(f"'{subdir}' is a file, not a folder. Use read_workspace_file instead.")

    rows = []
    for path in sorted(target.rglob("*")):
        if path.is_file():
            rel = path.relative_to(WORKSPACE_DIR).as_posix()
            rows.append(f"{rel} ({path.stat().st_size} bytes)")
    if not rows:
        return f"No files found under '{subdir}'."
    logger.info("Listed %d file(s) under %r", len(rows), subdir)
    return "\n".join(rows)


@mcp.tool(title="Read Workspace File", annotations=READ_ONLY)
def read_workspace_file(
    path: str,
    start_line: int = 1,
    max_lines: int = 120,
) -> str:
    """Read a UTF-8 text file inside workspace/ with 1-based line numbers.

    Always prefer search_workspace first for large files. max_lines is capped at 250.
    """
    if start_line < 1:
        raise ToolError("start_line must be >= 1.")
    if max_lines < 1 or max_lines > 250:
        raise ToolError("max_lines must be between 1 and 250.")

    target = _resolve_safe_path(path)
    if target.is_dir():
        raise ToolError(f"'{path}' is a directory. Use list_workspace_files instead.")

    try:
        lines = target.read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise ToolError(f"'{path}' is not a valid UTF-8 text file: {exc}") from None

    total = len(lines)
    if total == 0:
        return f"{path} is empty."
    if start_line > total:
        return f"start_line={start_line} is past end of file ({total} line(s) total)."

    end_idx = min(total, start_line - 1 + max_lines)
    numbered = [f"{i}: {lines[i - 1]}" for i in range(start_line, end_idx + 1)]
    header = f"FILE: {target.relative_to(WORKSPACE_DIR).as_posix()} (lines {start_line}-{end_idx} of {total})"
    logger.info("Read %s lines %d-%d", path, start_line, end_idx)
    return header + "\n" + "\n".join(numbered)


@mcp.tool(title="Search Workspace Text", annotations=READ_ONLY)
def search_workspace(query: str, max_matches: int = 15) -> SearchResult:
    """Case-insensitive substring search inside file CONTENTS (not filenames).

    Returns matching file paths, 1-based line numbers, and line snippets.
    To check whether a file exists or find files by name, use list_workspace_files.
    """
    needle = (query or "").strip()
    if len(needle) < 2:
        raise ToolError("query must be at least 2 characters long.")
    if max_matches < 1 or max_matches > 30:
        raise ToolError("max_matches must be between 1 and 30.")

    needle_lower = needle.lower()
    hits: list[SearchHit] = []
    truncated = False

    for path in sorted(WORKSPACE_DIR.rglob("*")):
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        rel = path.relative_to(WORKSPACE_DIR).as_posix()
        for line_no, line in enumerate(text.splitlines(), start=1):
            if needle_lower in line.lower():
                if len(hits) >= max_matches:
                    truncated = True
                    break
                hits.append(SearchHit(file=rel, line=line_no, text=line.strip()[:220]))
        if truncated:
            break

    logger.info("Search %r returned %d hit(s) (truncated=%s)", needle, len(hits), truncated)
    return SearchResult(
        query=needle,
        total_returned=len(hits),
        truncated=truncated,
        hits=hits,
    )


@mcp.tool(title="Get Tasks", annotations=READ_ONLY)
def get_tasks(
    status: Literal["all", "open", "in_progress", "done"] = "all",
) -> TaskList:
    """Return tracked tasks from tasks.json, optionally filtered by status."""
    rows = _load_tasks()
    filtered = rows if status == "all" else [r for r in rows if r.get("status") == status]
    items = [TaskItem.model_validate(r) for r in filtered]
    logger.info("Returned %d task(s) for status=%s", len(items), status)
    return TaskList(filter_status=status, count=len(items), tasks=items)


@mcp.tool(title="Add Task", annotations=ADDITIVE_WRITE)
def add_task(
    title: str,
    priority: Literal["low", "medium", "high"],
    notes: str = "",
) -> TaskItem:
    """Create a new 'open' task in tasks.json.

    Use ONLY when the user explicitly asks to add or create a task.
    Rejects duplicate titles (case-insensitive).
    """
    clean_title = (title or "").strip()
    if len(clean_title) < 3:
        raise ToolError("title must be at least 3 characters long.")

    rows = _load_tasks()
    if any((r.get("title") or "").strip().lower() == clean_title.lower() for r in rows):
        raise ToolError(
            f"Duplicate task: '{clean_title}' already exists in tasks.json. "
            "Call get_tasks() to inspect existing tasks."
        )

    next_id = max((int(r.get("id", 0)) for r in rows), default=0) + 1
    record = {
        "id": next_id,
        "title": clean_title,
        "priority": priority,
        "status": "open",
        "notes": (notes or "").strip(),
    }
    rows.append(record)
    _save_tasks(rows)
    logger.info("Added task #%d: %r (%s)", next_id, clean_title, priority)
    return TaskItem.model_validate(record)


@mcp.resource("workspace://summary")
def workspace_summary() -> str:
    """Read-only overview of files and task counts inside workspace/."""
    files = [p for p in WORKSPACE_DIR.rglob("*") if p.is_file()]
    tasks = _load_tasks()
    open_count = sum(1 for t in tasks if t.get("status") == "open")
    return (
        f"Workspace files: {len(files)}\n"
        f"Tracked tasks: {len(tasks)} total ({open_count} open)"
    )


@mcp.prompt()
def investigate_issue(symptom: str) -> str:
    """Reusable investigation prompt template for debugging workspace issues."""
    return (
        f"Investigate this symptom in the workspace: {symptom}\n"
        "1. Search logs and config files first using search_workspace.\n"
        "2. Read only the relevant line ranges to confirm evidence.\n"
        "3. Report the root cause with exact file:line citations and next steps.\n"
        "4. Do NOT modify tasks.json unless explicitly asked."
    )


if __name__ == "__main__":
    mcp.run()