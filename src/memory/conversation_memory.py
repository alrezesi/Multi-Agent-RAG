"""
In-memory conversation history for maintaining context.
"""

import logging
from typing import List, Dict, Any, Optional
from datetime import datetime
from collections import defaultdict

logger = logging.getLogger(__name__)


class ConversationMemory:
    """
    Manages conversation history per session.
    """

    def __init__(self, max_history: int = 10):
        self.max_history = max_history
        self._memory: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    def add(self, session_id: str, role: str, content: str, metadata: Optional[Dict] = None):
        """Add a message to conversation history."""
        msg = {
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
            "metadata": metadata or {}
        }
        history = self._memory[session_id]
        history.append(msg)

        if len(history) > self.max_history:
            self._memory[session_id] = history[-self.max_history:]

    def get(self, session_id: str, limit: Optional[int] = None) -> List[Dict]:
        """Get conversation history."""
        history = self._memory.get(session_id, [])
        if limit:
            return history[-limit:]
        return history

    def get_context(self, session_id: str, limit: int = 3) -> str:
        """Get formatted context from recent conversation."""
        history = self.get(session_id, limit)
        if not history:
            return ""

        parts = ["Previous conversation:"]
        for msg in history:
            emoji = "👤" if msg["role"] == "user" else "🤖"
            parts.append(f"{emoji} {msg['role'].title()}: {msg['content']}")

        return "\n".join(parts)

    def clear(self, session_id: str):
        """Clear session history."""
        if session_id in self._memory:
            del self._memory[session_id]

    def stats(self) -> dict:
        """Get memory statistics."""
        total_msgs = sum(len(msgs) for msgs in self._memory.values())
        return {
            "sessions": len(self._memory),
            "total_messages": total_msgs,
            "max_history": self.max_history
        }