"""Chat memory module for persisting conversation history and user information."""

from typing import Optional, List, Dict, Any
from datetime import datetime
import json
from pathlib import Path
import re

# Store chat history in memory (in production, use a database)
CHAT_HISTORY: Dict[str, List[Dict[str, Any]]] = {}
USER_INFO: Dict[str, Dict[str, str]] = {}

# Optionally persist to disk
MEMORY_DIR = Path(__file__).parent.parent / "data" / "memory"
MEMORY_DIR.mkdir(exist_ok=True)


def extract_user_name(message: str) -> Optional[str]:
    """Extract user name from message if mentioned."""
    # Pattern: "my name is X" or "i am X" or "call me X" or "i'm X"
    patterns = [
        r"my name is\s+([a-zA-Z\s]+?)(?:\.|,|$|\?|!)",
        r"i am\s+([a-zA-Z\s]+?)(?:\.|,|$|\?|!)",
        r"call me\s+([a-zA-Z\s]+?)(?:\.|,|$|\?|!)",
        r"i'm\s+([a-zA-Z\s]+?)(?:\.|,|$|\?|!)",
    ]

    # Find all matches (there may be multiple, e.g. "I'm not Maryam anymore, I'm Sara")
    candidates: List[str] = []
    for pattern in patterns:
        for m in re.finditer(pattern, message, re.IGNORECASE):
            name_raw = m.group(1).strip()
            name_raw = re.sub(r"\s+", " ", name_raw)
            candidates.append(name_raw)

    if not candidates:
        return None

    # Filter out candidates that clearly indicate negation like "not" or "no"
    negation_words = ["not", "no", "don't", "do not", "never", "no longer", "not anymore"]
    filtered: List[str] = []
    for c in candidates:
        low = c.lower()
        if any(neg in low for neg in negation_words):
            continue
        filtered.append(c)

    chosen = None
    if filtered:
        # Prefer the last non-negated mention (likely the new name)
        chosen = filtered[-1]
    else:
        # Fall back: try to clean the last candidate by removing negation words
        last = candidates[-1]
        cleaned = re.sub(r"\b(not|no|anymore|no longer)\b", "", last, flags=re.IGNORECASE).strip()
        cleaned = re.sub(r"\s+", " ", cleaned)
        chosen = cleaned if cleaned else last

    # Final cleanup: remove trailing filler words and title-case the name
    chosen = re.sub(r"\b(anymore|any more|no longer)\b", "", chosen, flags=re.IGNORECASE).strip()
    chosen = re.sub(r"^(my name is|i am|i'm|call me)\s+", "", chosen, flags=re.IGNORECASE).strip()

    if "," in chosen:
        chosen = chosen.split(",")[0].strip()

    name = " ".join(p.capitalize() for p in chosen.split())
    return name if name else None


def extract_movie_mentions(message: str) -> List[str]:
    """Extract movie names mentioned in 'I like X' or 'I love X' patterns."""
    movies = []
    
    # Patterns: "I like/love <movie>", "favorite movie is <movie>"
    patterns = [
        r"\b(?:i\s+)?(?:really\s+)?(?:like|love)\b\s+([A-Za-z0-9\s:\-\'\"]+?)(?:\.|,|$|\?|!)",
        r"(?:my\s+)?favorite\s+(?:movie\s+)?(?:is|:)?\s+([A-Za-z0-9\s:\-\'\"]+?)(?:\.|,|$|\?|!)",
    ]
    
    for pattern in patterns:
        for m in re.finditer(pattern, message, re.IGNORECASE):
            movie = m.group(1).strip()
            # Clean up
            movie = re.sub(r"\s+", " ", movie)
            movie = movie.strip('\'"')
            # Ignore negations
            if not re.search(r"\b(not|no|don't|never)\b", movie, re.IGNORECASE):
                movies.append(movie)
    
    return movies


def detect_history_question(message: str) -> bool:
    """Detect if a question is asking about chat history or previous mentions."""
    history_keywords = [
        r"\bremember\b",
        r"\bthat movie\b",
        r"\bearlier\b",
        r"\bbefore\b",
        r"\bprevious\b",
        r"\bdid i mention\b",
        r"\bwhat did i say\b",
        r"\bwhat did i tell\b",
        r"\bi said\b",
        r"\bi told\b",
        r"\bchat history\b",
        r"\bconversation\b",
        r"\bearlier in the chat\b",
        r"\bfrom before\b",
    ]
    
    message_lower = message.lower()
    return any(re.search(kw, message_lower) for kw in history_keywords)


def search_history_for_movies(session_id: str) -> List[str]:
    """Search chat history for movies mentioned by the user."""
    movies = []
    history = get_chat_history(session_id)
    
    for msg in history:
        if msg["role"] == "user":
            movie_mentions = extract_movie_mentions(msg["content"])
            movies.extend(movie_mentions)
    
    # Return unique movies in order
    seen = set()
    unique_movies = []
    for m in reversed(movies):  # Reverse to get most recent first
        if m.lower() not in seen:
            seen.add(m.lower())
            unique_movies.append(m)
    
    return unique_movies


def extract_user_attributes(message: str) -> Dict[str, str]:
    """Extract simple user attributes from a message.

    Currently extracts attributes like 'favorite movie' and simple 'I like X' statements.
    Returns a dict of attribute_key -> value (e.g., {'favorite_movie': 'Inception'}).
    """
    # Attribute extraction removed to keep memory minimal (only chat history and name)
    return {}


def add_to_history(session_id: str, role: str, content: str) -> None:
    """Add a message to chat history."""
    if session_id not in CHAT_HISTORY:
        CHAT_HISTORY[session_id] = []
    
    message = {
        "role": role,
        "content": content,
        "timestamp": datetime.now().isoformat()
    }
    CHAT_HISTORY[session_id].append(message)
    
    # Extract and store user info (only name)
    if role == "user":
        name = extract_user_name(content)
        if session_id not in USER_INFO:
            USER_INFO[session_id] = {}
        if name:
            USER_INFO[session_id]["name"] = name


def get_chat_history(session_id: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Get chat history for a session."""
    if session_id not in CHAT_HISTORY:
        return []
    
    history = CHAT_HISTORY[session_id]
    if limit:
        history = history[-limit:]
    return history


def get_user_info(session_id: str) -> Dict[str, str]:
    """Get stored user information."""
    return USER_INFO.get(session_id, {})


def get_user_name(session_id: str) -> Optional[str]:
    """Get user name if available."""
    return USER_INFO.get(session_id, {}).get("name")


def get_context_summary(session_id: str) -> str:
    """Generate a summary of chat context for the LLM."""
    user_info = get_user_info(session_id)
    history = get_chat_history(session_id, limit=5)  # Last 5 messages
    
    context = ""
    
    if user_info.get("name"):
        context += f"User's name: {user_info['name']}\n"
    
    if history:
        context += "\nRecent conversation:\n"
        for msg in history[-4:]:  # Last 4 messages for context
            role = msg["role"].upper()
            content = msg["content"][:100]  # Truncate for brevity
            context += f"- {role}: {content}\n"
    
    return context


def clear_session(session_id: str) -> None:
    """Clear all data for a session."""
    CHAT_HISTORY.pop(session_id, None)
    USER_INFO.pop(session_id, None)


def get_all_sessions() -> List[str]:
    """Get all active session IDs."""
    return list(CHAT_HISTORY.keys())
