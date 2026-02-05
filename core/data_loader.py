import json
from pathlib import Path
from typing import List, Dict

BASE_DIR = Path(__file__).parent.parent


def load_movie_documents() -> List[Dict]:
    """Load movie documents from JSON file."""
    doc_path = BASE_DIR / "data" / "movie_documents.json"
    
    with open(doc_path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_context_from_movies(movies: List[Dict]) -> str:
    """Build a context string from movie documents."""
    context_parts = []
    for movie in movies:
        context_parts.append(movie.get("text", ""))
    
    return "\n\n".join(context_parts)


def get_all_movies_context() -> str:
    """Get context from all movies."""
    movies = load_movie_documents()
    return build_context_from_movies(movies)


def search_movies(query: str, top_k: int = 10) -> List[Dict]:
    """
    Simple keyword-based search in movies.
    In production, use Pinecone or similar vector DB.
    """
    movies = load_movie_documents()
    query_lower = query.lower()
    query_words = query_lower.split()
    
    results = []
    for movie in movies:
        text = movie.get("text", "").lower()
        title = movie.get("title", "").lower()
        genres = movie.get("genres", "").lower()
        tags = [tag.lower() for tag in movie.get("tags", [])]
        
        # Simple scoring with partial word matching
        score = 0
        
        # Title match (highest priority)
        if query_lower in title:
            score += 10
        else:
            # Check for word-by-word match in title
            for word in query_words:
                if word in title:
                    score += 5
        
        # Genre match
        if query_lower in genres:
            score += 5
        else:
            for word in query_words:
                if word in genres:
                    score += 3
        
        # Tag match
        for word in query_words:
            if any(word in tag for tag in tags):
                score += 2
        
        # Text match
        for word in query_words:
            if word in text:
                score += 1
        
        if score > 0:
            results.append((movie, score))
    
    # Sort by score and return top_k
    results.sort(key=lambda x: x[1], reverse=True)
    return [movie for movie, _ in results[:top_k]]

