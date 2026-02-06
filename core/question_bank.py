from typing import List, Dict

QUESTION_BANK: List[Dict] = [
    {
        "id": 1,
        "question": "Which planet is known as the Red Planet?",
        "choices": {"A": "Venus", "B": "Mars", "C": "Jupiter", "D": "Saturn"},
        "correct_answer": "B",
    },
    {
        "id": 2,
        "question": "What is the capital city of France?",
        "choices": {"A": "Berlin", "B": "Madrid", "C": "Paris", "D": "Rome"},
        "correct_answer": "C",
    },
    {
        "id": 3,
        "question": "Which element has the chemical symbol 'O'?",
        "choices": {"A": "Gold", "B": "Oxygen", "C": "Silver", "D": "Hydrogen"},
        "correct_answer": "B",
    },
    {
        "id": 4,
        "question": "Who wrote the play 'Romeo and Juliet'?",
        "choices": {"A": "Charles Dickens", "B": "William Shakespeare", "C": "Mark Twain", "D": "Leo Tolstoy"},
        "correct_answer": "B",
    },
    {
        "id": 5,
        "question": "What is the largest ocean on Earth?",
        "choices": {"A": "Atlantic Ocean", "B": "Indian Ocean", "C": "Arctic Ocean", "D": "Pacific Ocean"},
        "correct_answer": "D",
    },
    {
        "id": 6,
        "question": "How many continents are there on Earth?",
        "choices": {"A": "5", "B": "6", "C": "7", "D": "8"},
        "correct_answer": "C",
    },
    {
        "id": 7,
        "question": "Which language is primarily spoken in Brazil?",
        "choices": {"A": "Spanish", "B": "Portuguese", "C": "French", "D": "English"},
        "correct_answer": "B",
    },
    {
        "id": 8,
        "question": "In computing, what does 'HTTP' stand for?",
        "choices": {"A": "HyperText Transfer Protocol", "B": "High Transfer Text Protocol", "C": "Hyperlink Transfer Tool", "D": "Home Transfer Protocol"},
        "correct_answer": "A",
    },
    {
        "id": 9,
        "question": "Who painted the Mona Lisa?",
        "choices": {"A": "Vincent van Gogh", "B": "Pablo Picasso", "C": "Leonardo da Vinci", "D": "Claude Monet"},
        "correct_answer": "C",
    },
    {
        "id": 10,
        "question": "What is the freezing point of water at sea level in Celsius?",
        "choices": {"A": "0", "B": "-10", "C": "32", "D": "100"},
        "correct_answer": "A",
    },
]

def pick_questions(all_questions: List[Dict], count: int = 5) -> List[Dict]:
    import random

    if count >= len(all_questions):
        return all_questions.copy()
    return random.sample(all_questions, count)
