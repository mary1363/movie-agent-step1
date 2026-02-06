from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import uuid

from core.session_manager import ensure_session, create_session, get_session, update_session
from core.game_engine import GRAPH
from core.langgraph_sim import State

app = FastAPI(title="Who Wants to Be a Millionaire - Common Knowledge Game")


class InputRequest(BaseModel):
    session_id: Optional[str] = None
    message: str


@app.post("/input")
def input_message(req: InputRequest):
    # Ensure session
    session_id = req.session_id
    if not session_id or not get_session(session_id):
        session_id = create_session()

    session = get_session(session_id)
    state: State = session["state"]
    current_node = session.get("current_node")

    message = req.message.strip()

    # If user types 'login <name>' and current node isn't set, start at login
    if not current_node and message.lower().startswith("login "):
        current_node = "login"

    # If user not logged in, force to login node
    if not state.get("logged_in") and not message.lower().startswith("login ") and current_node != "login":
        # prompt to login
        session["current_node"] = "login"
        update_session(session_id, current_node="login")
        return {"session_id": session_id, "response": "Please login first using: login <your_name>"}

    # Step through graph
    try:
        response_text, next_node = GRAPH.step(current_node, state, message)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    # Persist next node
    session["current_node"] = next_node
    update_session(session_id, state=state, current_node=next_node)

    # Return a summary
    return {
        "session_id": session_id,
        "response": response_text,
        "next_node": next_node,
        "state": {
            "user_name": state.get("user_name"),
            "logged_in": state.get("logged_in"),
            "game_active": state.get("game_active"),
            "current_question_index": state.get("current_question_index"),
            "score": state.get("score"),
        },
    }


@app.post("/login")
def login(session_id: Optional[str] = None, username: Optional[str] = None):
    if not username:
        raise HTTPException(status_code=400, detail="Provide username as query param")
    if not session_id:
        session_id = create_session()
    session = get_session(session_id)
    state: State = session["state"]
    state.set("user_name", username)
    state.set("logged_in", True)
    session["current_node"] = "confirm_play"
    update_session(session_id, state=state, current_node="confirm_play")
    return {"session_id": session_id, "response": f"Hi {username}. Do you want to play the game? (yes / no)"}
