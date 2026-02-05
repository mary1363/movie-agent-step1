from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional
import logging
import uuid

from agents.router import RouterAgent
from agents.comparison import ComparisonAgent
from agents.recommendation import RecommendationAgent
from core.memory import (
    add_to_history,
    get_chat_history,
    get_user_info,
    get_user_name,
    get_context_summary,
    clear_session,
    extract_user_name,
    detect_history_question,
    search_history_for_movies,
    USER_INFO
)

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
    # session_id removed - managed via cookies automatically!


class QuestionResponse(BaseModel):
    session_id: str
    question: str
    intent: str
    answer: str
    user_name: Optional[str] = None  # Will include user name if known
    has_user_info: bool = False  # True if we have info about user


@app.get("/health")
def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}


@app.get("/chat")
def get_current_chat(request: Request):
    """Get chat history for current session (from cookie)."""
    session_id = request.cookies.get("session_id")
    
    if not session_id:
        return {
            "status": "no_session",
            "message": "No active session. Send a question first to start a conversation."
        }
    
    history = get_chat_history(session_id)
    user_info = get_user_info(session_id)
    
    return {
        "session_id": session_id,
        "chat_history": history,
        "user_info": user_info,
        "message_count": len(history)
    }


@app.delete("/chat")
def clear_current_chat(request: Request):
    """Clear chat history for current session (from cookie)."""
    session_id = request.cookies.get("session_id")
    
    if not session_id:
        return {
            "status": "no_session",
            "message": "No active session to clear."
        }
    
    logger.warning(f"RESET: Clearing session {session_id}")
    
    # Clear session data from memory
    clear_session(session_id)
    
    response = JSONResponse(
        content={
            "status": "cleared",
            "session_id": session_id,
            "message": "Session cleared. Next question will start fresh."
        },
        status_code=200
    )
    # Clear the cookie by setting max_age=0
    response.delete_cookie(
        key="session_id",
        path="/",
        httponly=True,
        samesite="lax"
    )
    logger.warning(f"RESET: Cookie deletion sent to client")
    return response


@app.post("/reset")
def reset_session(request: Request):
    """Explicit reset endpoint - clears current session and removes cookie."""
    session_id = request.cookies.get("session_id")
    
    if session_id:
        logger.warning(f"RESET: Clearing session {session_id}")
        clear_session(session_id)
    
    response = JSONResponse(
        content={
            "status": "reset",
            "message": "Session has been reset. You can now start a fresh conversation."
        },
        status_code=200
    )
    # Clear the cookie
    response.delete_cookie(
        key="session_id",
        path="/",
        httponly=True,
        samesite="lax"
    )
    logger.warning(f"RESET: Session reset complete - cookie cleared")
    return response


@app.get("/chat/{session_id}")
def get_chat(session_id: str):
    """Get chat history and user info for a specific session (backward compatibility)."""
    history = get_chat_history(session_id)
    user_info = get_user_info(session_id)
    
    return {
        "session_id": session_id,
        "chat_history": history,
        "user_info": user_info,
        "message_count": len(history)
    }


@app.delete("/chat/{session_id}")
def clear_chat(session_id: str):
    """Clear chat history for a specific session (backward compatibility)."""
    clear_session(session_id)
    return {"status": "cleared", "session_id": session_id}


@app.post("/ask", response_model=QuestionResponse)
def ask(req: QuestionRequest, request: Request):
    """
    Main endpoint to ask movie questions.
    Routes to either comparison or recommendation agent automatically.
    Maintains chat history and user information across sessions using cookies.
    
    Just send: {"question": "your question"}
    Session is managed automatically via cookies!
    """
    try:
        if not req.question or not req.question.strip():
            raise HTTPException(status_code=400, detail="Question cannot be empty")
        
        # Get or create session from cookies
        session_id = request.cookies.get("session_id")
        if not session_id:
            session_id = str(uuid.uuid4())
            logger.warning(f"NEW_SESSION: Created fresh session {session_id} (no cookie from client)")
        else:
            logger.info(f"EXISTING_SESSION: Using session {session_id} from cookie")
        
        logger.info(f"Session: {session_id}")
        logger.info(f"Question: {req.question}")
        
        # Add user question to history
        add_to_history(session_id, "user", req.question)
        
        # Check if user mentioned their name
        mentioned_name = extract_user_name(req.question)
        stored_name = get_user_name(session_id)
        current_name = mentioned_name or stored_name
        has_user_info = bool(stored_name) or bool(mentioned_name)
        
        # Track if we've already greeted the user
        user_info = get_user_info(session_id)
        already_greeted = user_info.get("greeted", "false") == "true"
        
        # Detect if this is a history/memory-based question
        is_history_question = detect_history_question(req.question)
        
        if is_history_question:
            # User is asking about previous conversation or chat history
            movies_mentioned = search_history_for_movies(session_id)
            
            if movies_mentioned:
                # Found movies in history
                movie_list = ", ".join(movies_mentioned)
                response_text = f"Yes, I remember that in our conversation you mentioned you like: {movie_list}. Would you like more recommendations based on that?"
                intent = "memory_recall"
            else:
                # No movies found in history
                response_text = "I don't have any record of movies you mentioned in our chat history. Could you remind me which movie you're thinking of?"
                intent = "memory_recall"
        else:
            # Regular movie question - route to agents
            intent = router.run(req.question)
            logger.info(f"Intent: {intent}")

            # Get answer from appropriate agent
            if intent == "comparison":
                answer = comparison_agent.run(req.question)
            else:
                answer = recommendation_agent.run(req.question)

            # Only greet on first intro or when user introduces themselves for first time
            if mentioned_name and not stored_name:
                # First time user introduces themselves
                response_text = f"Hi {mentioned_name}! {answer}"
                # Mark that we've greeted them
                if session_id not in USER_INFO:
                    USER_INFO[session_id] = {}
                USER_INFO[session_id]["greeted"] = "true"
            elif not already_greeted and (stored_name or mentioned_name):
                # First interaction with known user, greet them once
                response_text = f"Hi {current_name}! {answer}"
                if session_id not in USER_INFO:
                    USER_INFO[session_id] = {}
                USER_INFO[session_id]["greeted"] = "true"
            else:
                # Regular response without greeting (already greeted or no name)
                response_text = answer
        
        logger.info(f"Response: {response_text[:50]}...")
        
        # Add assistant response to history
        add_to_history(session_id, "assistant", response_text)
        
        # Create response
        result = QuestionResponse(
            session_id=session_id,
            question=req.question,
            intent=intent if 'intent' in locals() else "generic",
            answer=response_text,
            user_name=current_name,
            has_user_info=has_user_info
        )
        
        # Return response with session cookie
        response = JSONResponse(
            content=result.dict(),
            status_code=200
        )
        # Set cookie that expires in 7 days
        response.set_cookie(
            key="session_id",
            value=session_id,
            max_age=7*24*60*60,  # 7 days
            httponly=True,
            samesite="lax"
        )
        return response
    
    except Exception as e:
        logger.error(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")

