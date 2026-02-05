from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import logging

from agents.router import RouterAgent
from agents.comparison import ComparisonAgent
from agents.recommendation import RecommendationAgent

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Movie Assistant API",
    description="One-box movie Q&A with intelligent routing",
    version="1.0.0"
)

# Initialize agents
router = RouterAgent()
comparison_agent = ComparisonAgent()
recommendation_agent = RecommendationAgent()


class QuestionRequest(BaseModel):
    question: str


class QuestionResponse(BaseModel):
    question: str
    intent: str
    answer: str


@app.get("/health")
def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}


@app.post("/ask", response_model=QuestionResponse)
def ask(req: QuestionRequest):
    """
    Main endpoint to ask movie questions.
    Routes to either comparison or recommendation agent automatically.
    """
    try:
        if not req.question or not req.question.strip():
            raise HTTPException(status_code=400, detail="Question cannot be empty")
        
        logger.info(f"Question: {req.question}")
        
        # Route the question
        intent = router.run(req.question)
        logger.info(f"Intent: {intent}")
        
        # Get answer from appropriate agent
        if intent == "comparison":
            answer = comparison_agent.run(req.question)
        else:  # recommendation or generic
            answer = recommendation_agent.run(req.question)
        
        logger.info(f"Answer: {answer[:50]}...")
        
        return QuestionResponse(
            question=req.question,
            intent=intent,
            answer=answer
        )
    
    except Exception as e:
        logger.error(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")

