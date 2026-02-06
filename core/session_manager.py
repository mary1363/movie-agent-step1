import uuid
from typing import Dict, Optional

from core.langgraph_sim import State

SESSIONS: Dict[str, Dict] = {}


def create_session(session_id: Optional[str] = None) -> str:
    if not session_id:
        session_id = str(uuid.uuid4())
    SESSIONS[session_id] = {
        "state": State({
            "user_name": None,
            "logged_in": False,
            "game_active": False,
            "current_question_index": 0,
            "score": 0,
            "questions": [],
            "answers_history": [],
            "game_over": False,
        }),
        "current_node": None,
    }
    return session_id


def get_session(session_id: str) -> Dict:
    return SESSIONS.get(session_id)


def ensure_session(session_id: Optional[str]) -> str:
    if not session_id or session_id not in SESSIONS:
        return create_session()
    return session_id


def update_session(session_id: str, *, state: State = None, current_node: str = None):
    sess = SESSIONS.get(session_id)
    if not sess:
        raise KeyError("Session not found")
    if state is not None:
        sess["state"] = state
    if current_node is not None:
        sess["current_node"] = current_node


def reset_session(session_id: str):
    if session_id in SESSIONS:
        del SESSIONS[session_id]
