import os

class Config:
    """Configuration - uses environment variables."""
    
    # OpenAI-compatible endpoint via LiteLLM
    # LiteLLM format: "openai/<model>" or custom provider
    MODEL_ID: str = os.getenv("MODEL_ID", "openai/gpt-4o")
    
    # These are used by LiteLLM to connect to OpenAI-compatible endpoints
    # Set OPENAI_API_KEY and optionally OPENAI_API_BASE in environment
    
    # E2B Configuration
    E2B_TIMEOUT: int = 300
    MAX_FIX_ATTEMPTS: int = 3
