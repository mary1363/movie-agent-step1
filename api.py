from fastapi import FastAPI
from pydantic import BaseModel
from typing import List

from agent import MovieRAGAgent

app = FastAPI(title="Movie RAG Agent API")

# Init agent once
agent = MovieRAGAgent()


# -------- Models --------
class QueryRequest(BaseModel):
    question: str


class SourceMovie(BaseModel):
    title: str
    genres: str
    avg_rating: float


class QueryResponse(BaseModel):
    answer: str
    sources: List[SourceMovie]


# -------- Endpoint --------
@app.post("/query", response_model=QueryResponse)
def query_movies(req: QueryRequest):
    result = agent.run(req.question)
    return result
