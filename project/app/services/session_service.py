"""
In-memory session store for conversation history.
Stores last N message pairs per session.
"""
from __future__ import annotations
from collections import defaultdict
from typing import List, Dict
from app.utils.config import get_settings

settings = get_settings()

# {sessionId: [{"role": "user"|"assistant", "content": str}, ...]}
_sessions: Dict[str, List[Dict[str, str]]] = defaultdict(list)


def get_history(session_id: str) -> List[Dict[str, str]]:
    return list(_sessions[session_id])


def add_exchange(session_id: str, user_msg: str, assistant_msg: str) -> None:
    history = _sessions[session_id]
    history.append({"role": "user", "content": user_msg})
    history.append({"role": "assistant", "content": assistant_msg})
    # Keep only the last N pairs (2 * N messages)
    max_msgs = settings.MAX_HISTORY_PAIRS * 2
    if len(history) > max_msgs:
        _sessions[session_id] = history[-max_msgs:]


def format_history_for_prompt(session_id: str) -> str:
    history = get_history(session_id)
    if not history:
        return "No prior conversation."
    lines = []
    for msg in history:
        role = "User" if msg["role"] == "user" else "Assistant"
        lines.append(f"{role}: {msg['content']}")
    return "\n".join(lines)


def clear_session(session_id: str) -> None:
    if session_id in _sessions:
        del _sessions[session_id]
