import asyncio
import os
from typing import Dict, Any
from google.adk.sessions import InMemorySessionService
from google.adk.runners import Runner
from google.genai.types import Content, Part
from src.config import Config
from src.orchestrator import CodeExecutionOrchestrator

async def run_orchestrator(user_message: str) -> Dict[str, Any]:
    """
    Run the full orchestration flow using Google ADK.
    
    Args:
        user_message: The user's request
        
    Returns:
        Final artifacts dict
    """
    # Setup
    app_name = "ds_agent_orchestrator"
    user_id = "user_001"
    session_id = "session_001"
    
    # Create session service (using InMemory for demo)
    # For persistence, use DatabaseSessionService or VertexAiSessionService
    session_service = InMemorySessionService()
    
    # Create session with initial state
    session = await session_service.create_session(
        app_name=app_name,
        user_id=user_id,
        session_id=session_id,
        state={
            # Session-scoped state (no prefix)
            "intent": "",
            "plan": "",
            "code": "",
            "error": "",
            "stdout": "",
            "stderr": "",
            "iterations": 0,
            
            # User-scoped state (persists across sessions for this user)
            "user:total_requests": 0,
            
            # App-scoped state (global)
            "app:version": "1.0.0"
        }
    )
    
    print(f"Session created: {session_id}")
    print(f"Initial state keys: {list(session.state.keys())}")
    
    # Create the orchestrator agent
    orchestrator = CodeExecutionOrchestrator(
        model_id=Config.MODEL_ID,
        max_fix_attempts=Config.MAX_FIX_ATTEMPTS
    )
    
    # Create runner
    runner = Runner(
        agent=orchestrator,
        app_name=app_name,
        session_service=session_service
    )
    
    # Run the orchestrator
    user_content = Content(parts=[Part(text=user_message)])
    
    final_artifacts = {}
    async for event in runner.run_async(
        user_id=user_id,
        session_id=session_id,
        new_message=user_content
    ):
        # Process all events; final state will be retrieved after
        pass
    
    # Get final state after all events processed
    final_session = await session_service.get_session(
        app_name=app_name,
        user_id=user_id,
        session_id=session_id
    )
    final_artifacts = final_session.state.get("artifacts", {})
    
    return final_artifacts


def main():
    """Example usage."""
    
    print("\n" + "="*60)
    print("DS AGENT ORCHESTRATOR - Google ADK Edition")
    print("="*60)
    
    # Check environment
    if not os.getenv("OPENAI_API_KEY"):
        print("\n⚠️  OPENAI_API_KEY not set!")
        print("Set it with: export OPENAI_API_KEY='your-key-here'")
        print("\nOptionally set:")
        print("  OPENAI_API_BASE - for custom endpoints")
        print("  MODEL_ID - model to use (default: openai/gpt-4o)")
        return
    
    # Example task
    task = """
    Create a Python script that:
    1. Generates a list of 10 random numbers between 1 and 100
    2. Calculates the mean, median, and standard deviation
    3. Prints the results in a formatted way
    """
    
    print(f"\nTask: {task.strip()}")
    
    # Run orchestrator
    result = asyncio.run(run_orchestrator(task))
    
    # Display results
    print("\n" + "="*60)
    print("FINAL RESULTS")
    print("="*60)
    
    print(f"\nSuccess: {result.get('success', False)}")
    print(f"Iterations: {result.get('iterations', 0)}")
    
    print("\n--- Generated Code ---")
    print(result.get('code', '(no code)'))
    
    print("\n--- Output ---")
    print(result.get('stdout', '(no output)'))
    
    if result.get('error'):
        print("\n--- Error ---")
        print(result.get('error'))


if __name__ == "__main__":
    main()
