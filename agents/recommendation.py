import re
from langchain_core.prompts import PromptTemplate
from core.llm import llm
from core.data_loader import search_movies, build_context_from_movies, load_movie_documents
from core.validator import validate_grounding
from config import config
from typing import Any


class RecommendationAgent:
    """
    RAG-based recommendation agent for suggesting movies.
    """
    
    def run(self, question: str) -> str:
        """
        Recommend movies based on the question.
        Returns recommendation grounded in movie data.
        """
        # Search for relevant movies
        relevant_movies = search_movies(question, top_k=config.RECOMMENDATION_TOP_K)
        
        # If no results, search with individual words
        if not relevant_movies:
            words = [w for w in question.split() if len(w) > 3]
            for word in words:
                relevant_movies = search_movies(word, top_k=5)
                if relevant_movies:
                    break
        
        # If still no results, load all movies
        if not relevant_movies:
            relevant_movies = load_movie_documents()[:config.RECOMMENDATION_TOP_K]
        
        # Avoid recommending the exact movie mentioned in the question (e.g., "like Inception")
        question_lower = question.lower()
        filtered = []
        for m in relevant_movies:
            title = m.get("title", "").lower()
            # remove if title appears in question
            if title and title in question_lower:
                continue
            # also remove if question contains title without year
            title_no_year = re.sub(r"\s*\(\d{4}\)", "", title)
            if title_no_year and title_no_year in question_lower:
                continue
            filtered.append(m)
        if filtered:
            relevant_movies = filtered

        # Build context
        context = build_context_from_movies(relevant_movies)
        
        # Create recommendation prompt
        prompt = PromptTemplate(
            input_variables=["context", "question"],
            template="""You are a movie recommendation expert. Suggest movies based ONLY on the provided data.

IMPORTANT:
- Use ONLY information from the context below
- Recommend specific movies with their titles and ratings
- Explain why they match the request
- Be helpful and informative

Context (Movie Data):
{context}

User Request:
{question}

Recommendation:"""
        )

        # call the LLM and normalize different return shapes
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



