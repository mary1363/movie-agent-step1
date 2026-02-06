Who Wants to Be a Millionaire – Common Knowledge Game
=====================================================

This is a minimal demo showing an agentic game flow modelled with a small LangGraph-like state machine and exposed via FastAPI.

How to run

1. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

2. Start the app with uvicorn:

```bash
uvicorn millionaire_app:app --reload
```

Endpoints

- POST /input
  - Body: { "session_id": "<optional>", "message": "..." }
  - Returns: agent text response + next node + small state snapshot

- POST /login
  - Query params: session_id (optional), username (required)
  - Example: POST /login?username=Alice

Sample flow (curl)

1) Login

```bash
curl -X POST "http://localhost:8000/input" -H "Content-Type: application/json" -d '{"message":"login Alice"}'
```

2) Confirm play

```bash
curl -X POST "http://localhost:8000/input" -H "Content-Type: application/json" -d '{"session_id":"<id-from-login>","message":"yes"}'
```

3) Answer questions with A/B/C/D (case-insensitive). After 5 questions you'll get a recap and final result.

Graph design

- State: stores `user_name`, `logged_in`, `game_active`, `current_question_index`, `score`, `questions`, `answers_history`, `game_over`.
- Nodes:
  - `login` -> parses `login <name>` and transitions to `confirm_play`.
  - `confirm_play` -> accepts yes/no or play/play again to start.
  - `ask_question` -> presents the current question and choices.
  - `validate_answer` -> checks A/B/C/D and records the response. Transitions to `update_score`.
  - `update_score` -> updates score and moves to next question or `game_over`.
  - `game_over` -> summarizes results and offers `play again`.

Notes

- This project uses a small, local `core/langgraph_sim.py` to simulate LangGraph-style nodes/state. That keeps the example self-contained and easy to run.
- To extend: add lifelines, difficulty levels, persistence, or integrate a real LangGraph library.
