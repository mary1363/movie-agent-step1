from typing import List
from dataclasses import dataclass

from langchain.tools import tool
from pinecone import Pinecone
from openai import OpenAI


# ---------- CONFIG ----------
INDEX_NAME = "movie-rag-index"
EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
TOP_K = 3
# ----------------------------


@dataclass
class SourceMovie:
    title: str
    genres: str
    avg_rating: float


# Init shared clients
pc = Pinecone()
index = pc.Index(INDEX_NAME)
client = OpenAI()


def embed(text: str) -> List[float]:
    emb = client.embeddings.create(
        model=EMBED_MODEL,
        input=text,
    )
    return emb.data[0].embedding


def retrieve_movie(movie_name: str) -> List[SourceMovie]:
    vector = embed(movie_name)

    results = index.query(
        vector=vector,
        top_k=TOP_K,
        include_metadata=True,
    )

    sources = []
    for m in results.get("matches", []):
        meta = m["metadata"]
        if movie_name.lower() in meta["title"].lower():
            sources.append(
                SourceMovie(
                    title=meta["title"],
                    genres=meta["genres"],
                    avg_rating=meta["avg_rating"],
                )
            )
    return sources


def build_context(movies: List[SourceMovie]) -> str:
    return "\n".join(
        f"- {m.title} (Genres: {m.genres}, Rating: {m.avg_rating})"
        for m in movies
    )


@tool("movie_comparison")
def compare_movies(movie1: str, movie2: str) -> dict:
    """
    Compare two movies using grounded movie data.
    Only uses information retrieved from the dataset.
    """

    sources_1 = retrieve_movie(movie1)
    sources_2 = retrieve_movie(movie2)

    if not sources_1 or not sources_2:
        return {
            "comparison": "I don't know based on the available movie data.",
            "sources": [],
        }

    sources = [sources_1[0], sources_2[0]]
    context = build_context(sources)

    prompt = f"""
You are a movie comparison assistant.
Compare the two movies below using ONLY the provided data.
Do not add external information.

Movies:
{context}

Comparison:
"""

    chat = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": "Answer strictly from provided data."},
            {"role": "user", "content": prompt},
        ],
    )

    return {
        "comparison": chat.choices[0].message.content,
        "sources": [s.__dict__ for s in sources],
    }
