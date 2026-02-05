from langchain_core.prompts import PromptTemplate
from core.llm import llm
from core.validator import validate_grounding
from core.data_loader import search_movies, build_context_from_movies, load_movie_documents
from config import config
from typing import Any


class ComparisonAgent:
    """
    RAG-based comparison agent for comparing movies.
    """
    
    def run(self, question: str) -> str:
        """
        Compare movies based on the question.
        Returns comparison answer grounded in movie data.
        """
        # Search for relevant movies
        relevant_movies = search_movies(question, top_k=config.COMPARISON_TOP_K)
        
        # If no results, search with individual words
        if not relevant_movies:
            words = [w for w in question.split() if len(w) > 3]
            for word in words:
                relevant_movies = search_movies(word, top_k=5)
                if relevant_movies:
                    break
        
        # If still no results, load all movies
        if not relevant_movies:
            relevant_movies = load_movie_documents()[:config.COMPARISON_TOP_K]
        
        # Build context
        context = build_context_from_movies(relevant_movies)
        
        # Create comparison prompt
        prompt = PromptTemplate(
            input_variables=["context", "question"],
            template="""You are a movie comparison expert. Compare movies based ONLY on the provided data.

IMPORTANT:
- Use ONLY information from the context below
- Compare the movies by genres, ratings, tags, and other details
- Mention specific movie titles and ratings
- Be helpful and informative

Context (Movie Data):
{context}

User Question:
{question}

Comparison:"""
        )

        resp = llm.invoke(prompt.format(context=context, question=question))

        def _text(r: Any) -> str:
            try:
                if hasattr(r, "content"):
                    return r.content
                if isinstance(r, dict):
                    return r.get("content") or r.get("text") or str(r)
                return str(r)
            except Exception:
                return str(r)

        answer = _text(resp).strip()

        # Validate grounding and refuse if ungrounded
        if config.VALIDATE_GROUNDING and not validate_grounding(answer, context):
            return "I don't know based on the provided data."

        return answer
