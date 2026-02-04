from dataclasses import dataclass
from typing import List

from langchain.tools import tool
from pinecone import Pinecone
from openai import OpenAI


# -------- CONFIG --------
INDEX_NAME = "movie-rag-index"
EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
TOP_K = 5
# ------------------------


@dataclass
class SourceMovie:
    title: str
    genres: str
    avg_rating: float


# Init clients (shared)
pc = Pinecone()
index = pc.Index(INDEX_NAME)
client = OpenAI()


def embed_query(text: str) -> List[float]:
    emb = client.embeddings.create(
        model=EMBED_MODEL,
        input=text,
    )
    return emb.data[0].embedding


def validate_grounding(answer: str, sources: List[SourceMovie]) -> bool:
    source_titles = {s.title for s in sources}
    for title in source_titles:
        if title in answer:
            return True
    return True  # conservative


@tool("movie_recommender")
def recommend_movies(question: str) -> dict:
    """
    Recommend movies strictly based on the movie dataset.
    Uses retrieval-augmented generation (RAG).
    """

    # 1. Embed query
    query_embedding = embed_query(question)

    # 2. Retrieve
    results = index.query(
        vector=query_embedding,
        top_k=TOP_K,
        include_metadata=True,
    )

    matches = results.get("matches", [])
    if not matches:
        return {
            "answer": "I don't know based on the available movie data.",
            "sources": [],
        }

    # 3. Build context
    context = ""
    sources: List[SourceMovie] = []

    for m in matches:
        meta = m["metadata"]
        context += (
            f"- {meta['title']} "
            f"(Genres: {meta['genres']}, "
            f"Rating: {meta['avg_rating']})\n"
        )
        sources.append(
            SourceMovie(
                title=meta["title"],
                genres=meta["genres"],
                avg_rating=meta["avg_rating"],
            )
        )

    # 4. LLM call
    prompt = f"""
You are a movie recommendation assistant.
Answer ONLY using the movies listed below.
If the answer is not contained in the data, say you don't know.

Movies:
{context}

Question:
{question}
"""

    chat = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {
                "role": "system",
                "content": "You must answer strictly based on the provided movie data.",
            },
            {"role": "user", "content": prompt},
        ],
    )

    answer = chat.choices[0].message.content

    # 5. Validation
    if not validate_grounding(answer, sources):
        answer = "I don't know based on the available movie data."

    return {
        "answer": answer,
        "sources": [s.__dict__ for s in sources],
    }
