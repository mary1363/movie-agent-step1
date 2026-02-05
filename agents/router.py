from langchain_core.prompts import PromptTemplate
from core.llm import llm
from typing import Any


class RouterAgent:
    """
    Router agent that determines the intent of user queries.
    Routes to appropriate agent (comparison or recommendation).
    """
    
    def run(self, question: str) -> str:
        """
        Determine the intent of the question.
        Returns either 'comparison' or 'recommendation'.
        """
        prompt = PromptTemplate(
            input_variables=["question"],
            template="""You are a query router for a movie assistant.

Analyze the user's question and determine their intent.

Return ONLY one word from these options:
- comparison: if they want to compare movies (e.g., "which is better", "compare", "difference")
- recommendation: if they want movie suggestions (e.g., "recommend", "suggest", "I like", "similar to")

Question:
{question}

Intent:"""
        )

        # normalize LLM response robustly (some LLM wrappers return different shapes)
        resp = llm.invoke(prompt.format(question=question))

        def _text(r: Any) -> str:
            try:
                if hasattr(r, "content"):
                    return r.content
                if isinstance(r, dict):
                    return r.get("content") or r.get("text") or str(r)
                # fallback to str
                return str(r)
            except Exception:
                return str(r)

        decision = _text(resp).strip().lower()

        # Validate response
        if "comparison" in decision:
            return "comparison"
        elif "recommendation" in decision:
            return "recommendation"
        else:
            # Default to recommendation if unclear
            return "recommendation"

