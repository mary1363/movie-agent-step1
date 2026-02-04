import json
from pathlib import Path
from typing import List

from pinecone import Pinecone, ServerlessSpec
from openai import OpenAI

# ---------------- CONFIG ----------------
INDEX_NAME = "movie-rag-index"
EMBED_MODEL = "text-embedding-3-small"
EMBED_DIM = 1536
BATCH_SIZE = 100
# ---------------------------------------

BASE_DIR = Path(__file__).parent
DOC_PATH = BASE_DIR / "movie_documents.json"


def embed_texts(texts: List[str]) -> List[List[float]]:
    client = OpenAI()
    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=texts,
    )
    return [d.embedding for d in response.data]


def ingest():
    # Load documents
    with open(DOC_PATH, "r", encoding="utf-8") as f:
        docs = json.load(f)

    pc = Pinecone()

    # Create index if needed
    existing = [i["name"] for i in pc.list_indexes()]
    if INDEX_NAME not in existing:
        pc.create_index(
            name=INDEX_NAME,
            dimension=EMBED_DIM,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1",
            ),
        )

    index = pc.Index(INDEX_NAME)

    # Batch ingestion
    for i in range(0, len(docs), BATCH_SIZE):
        batch = docs[i : i + BATCH_SIZE]

        texts = [d["text"] for d in batch]
        embeddings = embed_texts(texts)

        vectors = []
        for doc, emb in zip(batch, embeddings):
            vectors.append(
                {
                    "id": str(doc["movieId"]),
                    "values": emb,
                    "metadata": {
                        "title": doc["title"],
                        "genres": doc["genres"],
                        "avg_rating": doc["avg_rating"],
                        "rating_count": doc["rating_count"],
                    },
                }
            )

        index.upsert(vectors=vectors)

        print(f"Upserted {i + len(batch)} / {len(docs)}")

    print(f"✅ Ingested {len(docs)} movies into Pinecone index '{INDEX_NAME}'")


if __name__ == "__main__":
    ingest()

