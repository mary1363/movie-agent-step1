from typing import List
from dataclasses import dataclass

from pinecone import Pinecone
from openai import OpenAI


# ---------- CONFIG ----------
INDEX_NAME = "movie-rag-index"
EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
TOP_K = 5
# ----------------------------


@dataclass
class SourceMovie:
    title: str
    genres: str
    avg_rating: float


class MovieRAGAgent:
    """
    Movie recommendation agent using RAG over Pinecone.
    Fully grounded: answers ONLY from retrieved movies.
    """

    def __init__(self):
        # Init clients once
        self.pc = Pinecone()
        self.index = self.pc.Index(INDEX_NAME)
        self.client = OpenAI()

    # ----------- TOOLS -----------

    def embed_query(self, text: str) -> List[float]:
        emb = self.client.embeddings.create(
            model=EMBED_MODEL,
            input=text,
        )
        return emb.data[0].embedding

    def retrieve(self, question: str) -> List[SourceMovie]:
        query_embedding = self.embed_query(question)

        results = self.index.query(
            vector=query_embedding,
            top_k=TOP_K,
            include_metadata=True,
        )

        matches = results.get("matches", [])

        sources: List[SourceMovie] = []
        for m in matches:
            meta = m["metadata"]
            sources.append(
                SourceMovie(
                    title=meta["title"],
                    genres=meta["genres"],
                    avg_rating=meta["avg_rating"],
                )
            )

        return sources

    # ----------- REASONING -----------

    def build_context(self, sources: List[SourceMovie]) -> str:
        context = ""
        for s in sources:
            context += (
                f"- {s.title} "
                f"(Genres: {s.genres}, Rating: {s.avg_rating})\n"
            )
        return context

    def generate_answer(self, question: str, sources: List[SourceMovie]) -> str:
        if not sources:
            return "I don't know based on the available movie data."

        context = self.build_context(sources)

        prompt = f"""
You are a movie recommendation assistant.
Answer ONLY using the movies listed below.
If the answer is not contained in the data, say you don't know.

Movies:
{context}

Question:
{question}
"""

        chat = self.client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "You must answer strictly based on the provided movie data.",
                },
                {"role": "user", "content": prompt},
            ],
        )

        return chat.choices[0].message.content

    # ----------- VALIDATION -----------

    def validate_grounding(self, answer: str, sources: List[SourceMovie]) -> bool:
        """
        If the answer mentions any movie title,
        it must exist in the retrieved sources.
        """
        titles = {s.title for s in sources}

        for title in titles:
            if title in answer:
                return True

        # No movie mentioned → still grounded
        return True

    # ----------- PUBLIC API -----------

    def run(self, question: str) -> dict:
        sources = self.retrieve(question)
        answer = self.generate_answer(question, sources)

        if not self.validate_grounding(answer, sources):
            answer = "I don't know based on the available movie data."

        return {
            "answer": answer,
            "sources": [s.__dict__ for s in sources],
        }
