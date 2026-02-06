from typing import Tuple, Optional

from core.langgraph_sim import Graph, Node, State
from core.question_bank import pick_questions, QUESTION_BANK


def build_game_graph(question_count: int = 5) -> Graph:
    g = Graph()

    def login_handler(state: State, message: str) -> Tuple[str, Optional[str]]:
        # Expecting: login <username>
        parts = message.strip().split(maxsplit=1)
        if len(parts) == 2 and parts[0].lower() == "login":
            name = parts[1].strip()
            state.set("user_name", name)
            state.set("logged_in", True)
            return f"Hi {name}. Do you want to play the game? (yes / no)", "confirm_play"
        else:
            return "Please login using: login <your_name>", None

    def confirm_play_handler(state: State, message: str) -> Tuple[str, Optional[str]]:
        msg = message.strip().lower()
        if msg in ("yes", "y"):
            # initialize game
            questions = pick_questions(QUESTION_BANK, count=question_count)
            state.set("questions", questions)
            state.set("current_question_index", 0)
            state.set("score", 0)
            state.set("answers_history", [])
            state.set("game_active", True)
            state.set("game_over", False)
            return "Starting game!", "ask_question"
        elif msg in ("no", "n"):
            return "Okay. Say 'play' or 'play again' to start later.", None
        elif msg.lower() in ("play", "play again"):
            # allow direct play from here
            questions = pick_questions(QUESTION_BANK, count=question_count)
            state.set("questions", questions)
            state.set("current_question_index", 0)
            state.set("score", 0)
            state.set("answers_history", [])
            state.set("game_active", True)
            state.set("game_over", False)
            return "Starting game!", "ask_question"
        else:
            return "Please answer 'yes' or 'no'.", "confirm_play"

    def ask_question_handler(state: State, message: str) -> Tuple[str, Optional[str]]:
        # message ignored here; just present current question
        idx = state.get("current_question_index", 0)
        questions = state.get("questions", [])
        if idx >= len(questions):
            return "No more questions.", "game_over"
        q = questions[idx]
        choices_lines = [f"{k}: {v}" for k, v in q["choices"].items()]
        text = f"Question {idx+1}: {q['question']}\n" + "\n".join(choices_lines)
        text += "\nPlease answer A/B/C/D"
        return text, "validate_answer"

    def validate_answer_handler(state: State, message: str) -> Tuple[str, Optional[str]]:
        msg = message.strip().upper()
        if msg == "PLAY AGAIN" or msg == "PLAY":
            # quick restart
            questions = pick_questions(QUESTION_BANK, count=question_count)
            state.set("questions", questions)
            state.set("current_question_index", 0)
            state.set("score", 0)
            state.set("answers_history", [])
            state.set("game_active", True)
            state.set("game_over", False)
            return "Restarting game!", "ask_question"

        if msg not in ("A", "B", "C", "D"):
            return "Invalid answer. Please reply with A, B, C, or D.", "validate_answer"

        idx = state.get("current_question_index", 0)
        questions = state.get("questions", [])
        if idx >= len(questions):
            return "No active question. Say 'play' to start a game.", None

        q = questions[idx]
        correct = q["correct_answer"].upper()
        is_correct = (msg == correct)
        # record answer
        history = state.get("answers_history", [])
        history.append({"question_index": idx + 1, "user_answer": msg, "correct_answer": correct})
        state.set("answers_history", history)
        state.set("_last_correct", is_correct)
        # move to update score node
        return ("Correct!" if is_correct else f"Wrong. The correct answer was {correct}"), "update_score"

    def update_score_handler(state: State, message: str) -> Tuple[str, Optional[str]]:
        # message contains the 'Correct!' or 'Wrong...' message from previous handler
        last_correct = state.get("_last_correct", False)
        score = state.get("score", 0)
        if last_correct:
            score += 1
            state.set("score", score)

        # advance question index
        idx = state.get("current_question_index", 0) + 1
        state.set("current_question_index", idx)

        questions = state.get("questions", [])
        if idx >= len(questions):
            return (f"Answer recorded. Current score: {score}/{len(questions)}"), "game_over"
        else:
            return (f"Answer recorded. Current score: {score}/{len(questions)}"), "ask_question"

    def game_over_handler(state: State, message: str) -> Tuple[str, Optional[str]]:
        score = state.get("score", 0)
        questions = state.get("questions", [])
        history = state.get("answers_history", [])
        total = len(questions)
        win = score >= 3
        result_line = "Winner (1,000,000) 🎉" if win else "No prize."
        lines = [f"Game over. Final score: {score}/{total}", result_line, "Recap:"]
        for h in history:
            qidx = h["question_index"]
            ua = h["user_answer"]
            ca = h["correct_answer"]
            lines.append(f"Q{qidx}: You answered {ua} | Correct {ca}")

        lines.append("Type 'play again' to replay.")
        state.set("game_active", False)
        state.set("game_over", True)
        return "\n".join(lines), None

    # Create nodes and wire into graph
    g.add_node(Node("login", login_handler))
    g.add_node(Node("confirm_play", confirm_play_handler))
    g.add_node(Node("ask_question", ask_question_handler))
    g.add_node(Node("validate_answer", validate_answer_handler))
    g.add_node(Node("update_score", update_score_handler))
    g.add_node(Node("game_over", game_over_handler))
    g.set_start("login")
    return g


# Provide a default graph instance
GRAPH = build_game_graph()
