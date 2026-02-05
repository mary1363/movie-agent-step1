"""Simple configuration module for the movie agents project.

Provides runtime-configurable constants via environment variables
with sensible defaults for local development.
"""
import os


class Config:
    RECOMMENDATION_TOP_K: int = int(os.getenv("RECOMMENDATION_TOP_K", "5"))
    COMPARISON_TOP_K: int = int(os.getenv("COMPARISON_TOP_K", "5"))
    VALIDATE_GROUNDING: bool = os.getenv("VALIDATE_GROUNDING", "true").lower() in ("1", "true", "yes")

    # LLM-related defaults (core/llm.py uses env vars directly)
    LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-3.5-turbo")
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0"))


config = Config()
