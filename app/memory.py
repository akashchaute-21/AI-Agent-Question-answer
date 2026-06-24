"""In-memory conversation memory scoped by session id.

This is the chosen engineering improvement (one of several). It keeps a bounded
sliding window of prior turns so the agent can resolve follow-up questions like
"and what's her email?" after a previous lookup. A bound prevents unbounded
context growth and runaway token costs.
"""
from __future__ import annotations

import threading
from collections import defaultdict
from typing import Any

from .config import settings


class ConversationMemory:
    def __init__(self, max_turns: int) -> None:
        # max_turns counts user+assistant "pairs"; we store messages flat.
        self._max_messages = max_turns * 2
        self._store: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self._lock = threading.Lock()

    def get(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._store[session_id])

    def append(self, session_id: str, message: dict[str, Any]) -> None:
        with self._lock:
            history = self._store[session_id]
            history.append(message)
            # Trim from the front but never start the window on a tool message,
            # which would be invalid without its preceding assistant tool_call.
            if len(history) > self._max_messages:
                excess = len(history) - self._max_messages
                while excess < len(history) and history[excess].get("role") == "tool":
                    excess += 1
                del history[:excess]

    def reset(self, session_id: str) -> None:
        with self._lock:
            self._store.pop(session_id, None)


memory = ConversationMemory(max_turns=settings.max_history_turns)