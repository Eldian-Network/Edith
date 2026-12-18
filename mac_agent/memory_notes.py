"""Persistent Local Memory & Notes for Edith.

- Saves user notes locally in `<data_dir>/edith_notes.json` (~/Library/Application Support/Edith/edith_notes.json
  when running as Edith.app — 100% local, never leaves the Mac).
- Saved notes are automatically injected into Edith's system prompt on every startup
  and refreshed immediately when notes change, so Edith remembers preferences, server
  names, project paths, workflows, and personal facts across all future sessions.
- Deleting a note is classified as 'dangerous' (Touch ID required) and backs up
  `edith_notes.json` into `trash_backup/` first.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from mac_agent.config import EdithConfig
from mac_agent.logging_setup import get_agent_logger
from mac_agent.safety import SafetyGate
from mac_agent.tools import ToolRegistry, ToolSpec


class NotesMemoryStore:
    """Local JSON-backed persistent notes store for Edith."""

    def __init__(
        self,
        config: EdithConfig,
        *,
        safety_gate: SafetyGate | None = None,
        on_change: Callable[[], None] | None = None,
    ) -> None:
        self.config = config
        self.safety_gate = safety_gate
        self._on_change = on_change
        self.notes_path = (config.data_dir / "edith_notes.json").resolve()
        self._log = get_agent_logger()

    def _load(self) -> list[dict[str, Any]]:
        if not self.notes_path.exists():
            return []
        try:
            data = json.loads(self.notes_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def _save(self, notes: list[dict[str, Any]], *, backup_first: bool = False) -> None:
        self.notes_path.parent.mkdir(parents=True, exist_ok=True)
        if backup_first and self.notes_path.exists() and self.safety_gate is not None:
            self.safety_gate.backup_file(self.notes_path)
        self.notes_path.write_text(json.dumps(notes, indent=2, ensure_ascii=False), encoding="utf-8")
        if self._on_change is not None:
            try:
                self._on_change()
            except Exception:
                pass

    def save_note(self, content: str, title: str = "", tags: str = "") -> str:
        """Save or update a persistent note so Edith can use it in all future sessions."""
        clean_content = content.strip()
        if not clean_content:
            raise ValueError("Note content must not be empty.")

        clean_title = title.strip() or clean_content[:50].strip()
        tag_list = [t.strip().lower() for t in tags.split(",") if t.strip()]
        now = datetime.now(timezone.utc).isoformat()
        notes = self._load()

        # If a note with the exact same title exists (case-insensitive), update it in place
        for existing in notes:
            if str(existing.get("title", "")).strip().lower() == clean_title.lower():
                existing["content"] = clean_content
                if tag_list:
                    existing["tags"] = sorted(set(existing.get("tags", [])) | set(tag_list))
                existing["updated_at"] = now
                self._save(notes, backup_first=True)
                self._log.info("Updated saved note '%s'.", clean_title)
                return f"Updated note '{clean_title}'. I will remember this for future requests."

        note = {
            "id": uuid.uuid4().hex[:8],
            "title": clean_title,
            "content": clean_content,
            "tags": tag_list,
            "created_at": now,
            "updated_at": now,
        }
        notes.append(note)
        self._save(notes, backup_first=False)
        self._log.info("Saved new note '%s' (id=%s).", clean_title, note["id"])
        return f"Saved note '{clean_title}' (id={note['id']}). I will remember and use this in future requests."

    def list_notes(self) -> str:
        """Return all saved notes."""
        notes = self._load()
        if not notes:
            return "No saved notes yet."
        lines = []
        for n in notes:
            tag_str = f" [{', '.join(n['tags'])}]" if n.get("tags") else ""
            lines.append(f"- ({n.get('id')}) {n.get('title')}{tag_str}: {n.get('content')}")
        return "\n".join(lines)

    def search_notes(self, query: str) -> str:
        """Search saved notes by title, content, or tags."""
        q = query.strip().lower()
        if not q:
            return self.list_notes()
        notes = self._load()
        hits = []
        for n in notes:
            haystack = " ".join(
                [
                    str(n.get("title", "")),
                    str(n.get("content", "")),
                    " ".join(str(t) for t in n.get("tags", [])),
                ]
            ).lower()
            if q in haystack:
                hits.append(f"- ({n.get('id')}) {n.get('title')}: {n.get('content')}")
        return "\n".join(hits) if hits else f"No saved notes matching '{query}'."

    def delete_note(self, title_or_id: str) -> str:
        """Delete a saved note by title or ID (dangerous; requires Touch ID + backs up first)."""
        target = title_or_id.strip().lower()
        if not target:
            raise ValueError("Provide a note title or ID to delete.")
        notes = self._load()
        kept = [
            n
            for n in notes
            if str(n.get("id", "")).lower() != target
            and str(n.get("title", "")).strip().lower() != target
        ]
        if len(kept) == len(notes):
            return f"No saved note found matching '{title_or_id}'."
        self._save(kept, backup_first=True)
        self._log.info("Deleted saved note '%s'.", title_or_id)
        return f"Deleted note '{title_or_id}' (previous notes file backed up to trash_backup)."

    def format_for_system_prompt(self, max_notes: int = 25, max_chars: int = 2500) -> str:
        """Render a concise summary of saved notes for Edith's system prompt so she uses them automatically."""
        notes = self._load()
        if not notes:
            return ""
        lines: list[str] = []
        total = 0
        # Most recently updated notes first
        ordered = sorted(notes, key=lambda n: str(n.get("updated_at", "")), reverse=True)
        for n in ordered[:max_notes]:
            entry = f"- {n.get('title')}: {n.get('content')}"
            if total + len(entry) > max_chars:
                break
            lines.append(entry)
            total += len(entry)
        return "\n".join(lines)


def register_memory_note_tools(
    registry: ToolRegistry,
    config: EdithConfig,
    *,
    safety_gate: SafetyGate | None = None,
    brain: Any | None = None,
    store: NotesMemoryStore | None = None,
    on_change: Callable[[], None] | None = None,
) -> NotesMemoryStore:
    """Register persistent note-saving and retrieval tools."""
    mem = store or NotesMemoryStore(config, safety_gate=safety_gate, on_change=on_change)

    registry.register(
        ToolSpec(
            name="save_note",
            description=(
                "Save something as a persistent note so Edith remembers it across future sessions "
                "and uses it to help the user automatically."
            ),
            parameters={
                "content": {"type": "string", "description": "The fact, instruction, preference, or note to remember."},
                "title": {"type": "string", "description": "Short title for the note (optional)."},
                "tags": {"type": "string", "description": "Optional comma-separated tags, e.g. 'server,coding'."},
            },
            required=["content"],
            func=mem.save_note,
            risk_level="safe",
            preview_fn=lambda a: f"Save persistent note '{a.get('title') or str(a.get('content', ''))[:40]}'",
        )
    )
    registry.register(
        ToolSpec(
            name="search_notes",
            description="Search Edith's saved persistent notes by keyword, title, or tag.",
            parameters={"query": {"type": "string", "description": "Keyword to search in saved notes."}},
            required=["query"],
            func=mem.search_notes,
            risk_level="safe",
            preview_fn=lambda a: f"Search saved notes for '{a.get('query')}'",
        )
    )
    registry.register(
        ToolSpec(
            name="list_notes",
            description="List all persistent notes Edith has saved.",
            parameters={},
            required=[],
            func=mem.list_notes,
            risk_level="safe",
            preview_fn=lambda _: "List all saved persistent notes",
        )
    )
    registry.register(
        ToolSpec(
            name="delete_note",
            description="Delete a saved persistent note by title or ID (requires Touch ID).",
            parameters={"title_or_id": {"type": "string", "description": "Exact title or 8-char ID of the note to delete."}},
            required=["title_or_id"],
            func=mem.delete_note,
            risk_level="dangerous",
            preview_fn=lambda a: f"Delete saved note '{a.get('title_or_id')}'",
        )
    )
    return mem
