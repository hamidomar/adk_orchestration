"""
Agent Development & Orchestration using Google ADK
===================================================

This script implements the agent orchestration flow using Google ADK's
native state management, session handling, and agent patterns.

Configured to work with OpenAI-compatible endpoints via LiteLLM.

Flow:
1. Initialize Orchestrator (Runner + SessionService)
2. Create Session with GlobalState
3. Intent Node - Classify intent
4. Intent Node - Query KB for context
5. Planner Node - Generate step-by-step Plan
6. Execution Agent - Generate Code
7. RunCode in Sandbox (E2B) - Capture outputs
8. Error Loop with FixCode
9. Artifacts Ready
"""

import asyncio
from typing import Optional, List, Dict, Any, AsyncGenerator

# Google ADK imports
from google.adk.agents import LlmAgent, SequentialAgent, LoopAgent, BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.sessions import InMemorySessionService, Session
from google.adk.events import Event, EventActions
from google.adk.runners import Runner
from google.adk.tools import FunctionTool
from google.adk.agents.callback_context import CallbackContext
from google.genai.types import Content, Part

# For OpenAI compatibility
from google.adk.models import LiteLlm

# E2B for sandboxed execution
from e2b_code_interpreter import Sandbox

import os


# =============================================================================
# CONFIGURATION
# =============================================================================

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


# =============================================================================
# KNOWLEDGE BASE (PLACEHOLDER)
# =============================================================================

class KnowledgeBase:
    """
    Placeholder Knowledge Base.
    
    TODO: Replace with your implementation:
    - ChromaDB for vector search
    - Pinecone for managed vectors
    - Simple JSON store
    """
    
    def __init__(self):
        self._documents: List[Dict[str, Any]] = []
    
    def query(self, query: str, top_k: int = 5) -> str:
        """Query KB and return context string."""
        # TODO: Implement actual search
        return "No knowledge base context available (placeholder)."
    
    def add_document(self, doc_id: str, content: str, metadata: dict = None):
        """Add document to KB."""
        self._documents.append({
            "id": doc_id,
            "content": content,
            "metadata": metadata or {}
        })


# Global KB instance
knowledge_base = KnowledgeBase()


# =============================================================================
# TOOLS (for ADK agents)
# =============================================================================

def query_knowledge_base(query: str) -> str:
    """
    Query the knowledge base for relevant context.
    
    Args:
        query: The search query based on user intent
        
    Returns:
        Relevant context from the knowledge base
    """
    return knowledge_base.query(query)


def execute_code_in_sandbox(code: str) -> Dict[str, Any]:
    """
    Execute Python code in E2B sandbox.
    
    Args:
        code: Python code to execute
        
    Returns:
        Dict with stdout, stderr, error_detected, error_message
    """
    result = {
        "stdout": "",
        "stderr": "",
        "error_detected": False,
        "error_message": None
    }
    
    try:
        # E2B v2.x API: use Sandbox.create() as context manager
        with Sandbox.create() as sandbox:
            execution = sandbox.run_code(code)
            
            # execution.logs is a Logs object with .stdout and .stderr lists
            if execution.logs:
                if execution.logs.stdout:
                    result["stdout"] = "\n".join(execution.logs.stdout)
                if execution.logs.stderr:
                    result["stderr"] = "\n".join(execution.logs.stderr)
            
            # Check for errors
            if execution.error:
                result["error_detected"] = True
                result["error_message"] = f"{execution.error.name}: {execution.error.value}\n{execution.error.traceback}"
            
            # Also capture text result if present
            if execution.text:
                if result["stdout"]:
                    result["stdout"] += "\n" + execution.text
                else:
                    result["stdout"] = execution.text
                
    except Exception as e:
        result["error_detected"] = True
        result["error_message"] = str(e)
    
    return result


def update_state_with_result(
    context: CallbackContext,
    code: str,
    stdout: str,
    stderr: str,
    error: Optional[str]
) -> str:
    """
    Update session state with execution results.
    This tool is used by the orchestrator to track state.
    
    Args:
        context: ADK callback context for state access
        code: The executed code
        stdout: Standard output
        stderr: Standard error
        error: Error message if any
        
    Returns:
        Status message
    """
    # Using ADK's state management with proper prefixes
    context.state["code"] = code
    context.state["stdout"] = stdout
    context.state["stderr"] = stderr
    context.state["error"] = error or ""
    context.state["temp:last_execution_success"] = error is None
    
    # Increment iteration counter
    iterations = context.state.get("iterations", 0)
    context.state["iterations"] = iterations + 1
    
    return "State updated successfully"


# =============================================================================
# ADK AGENTS
# =============================================================================

def create_intent_classifier(model_id: str) -> LlmAgent:
    """Create the intent classification agent."""
    return LlmAgent(
        name="IntentClassifier",
        model=LiteLlm(model=model_id),
        instruction="""You are an intent classifier for a code generation system.
        
Analyze the user's message and classify their intent into ONE of these categories:
- CODE_GENERATION: User wants to create new code
- CODE_MODIFICATION: User wants to modify existing code  
- CODE_EXPLANATION: User wants explanation of code or concepts
- DATA_ANALYSIS: User wants to analyze data
- DEBUGGING: User wants help fixing bugs
- OTHER: Anything else

Respond with ONLY the category name, nothing else.""",
        output_key="intent"  # Automatically saves to state["intent"]
    )


def create_planner(model_id: str) -> LlmAgent:
    """Create the planning agent."""
    return LlmAgent(
        name="Planner",
        model=LiteLlm(model=model_id),
        instruction="""You are a planning agent for code development tasks.

The user's intent has been classified as: {intent}
Knowledge base context: {kb_context}

Based on the user's request, generate a clear step-by-step plan.

Format your response as:
## Plan
1. [First step]
2. [Second step]
...

Keep the plan concise but complete. Focus on actionable steps.""",
        output_key="plan"  # Saves to state["plan"]
    )


def create_code_generator(model_id: str) -> LlmAgent:
    """Create the code generation agent."""
    return LlmAgent(
        name="CodeGenerator",
        model=LiteLlm(model=model_id),
        instruction="""You are a code generation agent.

Intent: {intent}
Plan: {plan}

Generate clean, working Python code based on the plan.

IMPORTANT:
- Write complete, runnable code
- Include necessary imports
- Add comments for clarity
- Handle potential errors gracefully

Respond with ONLY the Python code, no explanations.
Do NOT wrap in markdown code blocks.""",
        output_key="code"  # Saves to state["code"]
    )


def create_code_fixer(model_id: str) -> LlmAgent:
    """Create the code fixing agent."""
    return LlmAgent(
        name="CodeFixer",
        model=LiteLlm(model=model_id),
        instruction="""You are a debugging agent.

The following code produced an error:

```python
{code}
```

Stdout before error:
{stdout}

Error/Traceback:
{error}

Analyze the error and fix the code. 
Respond with ONLY the fixed Python code, no explanations.
Do NOT wrap in markdown code blocks.""",
        output_key="code"  # Overwrites state["code"] with fixed version
    )


# =============================================================================
# CUSTOM ORCHESTRATOR AGENT
# =============================================================================

class CodeExecutionOrchestrator(BaseAgent):
    """
    Custom ADK agent that orchestrates the full code generation and execution flow.
    
    This demonstrates how to build a custom agent using ADK's BaseAgent.
    It manages:
    - Intent classification
    - Knowledge base querying  
    - Plan generation
    - Code generation
    - Sandbox execution with error retry loop
    """
    
    # Declare fields for Pydantic (BaseAgent is a Pydantic model)
    model_id: str = Config.MODEL_ID
    max_fix_attempts: int = Config.MAX_FIX_ATTEMPTS
    
    def __init__(
        self,
        model_id: str = Config.MODEL_ID,
        max_fix_attempts: int = Config.MAX_FIX_ATTEMPTS,
        **kwargs
    ):
        # Create sub-agents BEFORE calling super().__init__
        intent_classifier = create_intent_classifier(model_id)
        planner = create_planner(model_id)
        code_generator = create_code_generator(model_id)
        code_fixer = create_code_fixer(model_id)
        
        # Initialize BaseAgent with sub_agents
        super().__init__(
            name="CodeExecutionOrchestrator",
            model_id=model_id,
            max_fix_attempts=max_fix_attempts,
            sub_agents=[
                intent_classifier,
                planner,
                code_generator,
                code_fixer
            ],
            **kwargs
        )
    
    @property
    def intent_classifier(self) -> LlmAgent:
        """Get the intent classifier sub-agent."""
        return self.sub_agents[0]
    
    @property
    def planner(self) -> LlmAgent:
        """Get the planner sub-agent."""
        return self.sub_agents[1]
    
    @property
    def code_generator(self) -> LlmAgent:
        """Get the code generator sub-agent."""
        return self.sub_agents[2]
    
    @property
    def code_fixer(self) -> LlmAgent:
        """Get the code fixer sub-agent."""
        return self.sub_agents[3]
    
    @property
    def kb(self):
        """Get the knowledge base."""
        return knowledge_base
    
    async def _run_async_impl(
        self, 
        ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        """
        Core orchestration logic implementing the flow from the diagram.
        """
        session = ctx.session
        
        # Initialize state
        session.state["iterations"] = 0
        session.state["kb_context"] = ""
        
        print("\n" + "="*60)
        print("STEP 1: Intent Classification")
        print("="*60)
        
        # Run intent classifier
        async for event in self.intent_classifier.run_async(ctx):
            yield event
        
        intent = session.state.get("intent", "OTHER")
        print(f"Classified intent: {intent}")
        
        print("\n" + "="*60)
        print("STEP 2: Query Knowledge Base")
        print("="*60)
        
        # Query KB and store in state
        kb_context = self.kb.query(intent)
        session.state["kb_context"] = kb_context
        print(f"KB context: {kb_context[:100]}...")
        
        # Yield event for KB query
        yield Event(
            invocation_id=ctx.invocation_id,
            author=self.name,
            actions=EventActions(state_delta={"kb_context": kb_context})
        )
        
        print("\n" + "="*60)
        print("STEP 3: Generate Plan")
        print("="*60)
        
        # Run planner
        async for event in self.planner.run_async(ctx):
            yield event
        
        print(f"Plan generated: {session.state.get('plan', '')[:200]}...")
        
        print("\n" + "="*60)
        print("STEP 4: Generate Code")
        print("="*60)
        
        # Run code generator
        async for event in self.code_generator.run_async(ctx):
            yield event
        
        print(f"Code generated ({len(session.state.get('code', ''))} chars)")
        
        print("\n" + "="*60)
        print("STEP 5: Execute in Sandbox (with retry loop)")
        print("="*60)
        
        # Execution loop with error fixing
        attempts = 0
        while attempts < self.max_fix_attempts:
            attempts += 1
            session.state["iterations"] = attempts
            
            print(f"\nAttempt {attempts}:")
            
            # Execute code in sandbox
            code = session.state.get("code", "")
            result = execute_code_in_sandbox(code)
            
            # Update state with results
            session.state["stdout"] = result["stdout"]
            session.state["stderr"] = result["stderr"]
            session.state["error"] = result.get("error_message", "")
            
            # Yield execution result event
            yield Event(
                invocation_id=ctx.invocation_id,
                author=self.name,
                actions=EventActions(state_delta={
                    "stdout": result["stdout"],
                    "stderr": result["stderr"],
                    "error": result.get("error_message", ""),
                    "iterations": attempts
                })
            )
            
            if not result["error_detected"]:
                print("✓ Execution successful!")
                session.state["temp:execution_success"] = True
                break
            else:
                print(f"✗ Error: {result['error_message'][:100]}...")
                
                if attempts < self.max_fix_attempts:
                    print("  → Attempting to fix...")
                    # Run code fixer
                    async for event in self.code_fixer.run_async(ctx):
                        yield event
                else:
                    print("  → Max attempts reached")
                    session.state["temp:execution_success"] = False
        
        print("\n" + "="*60)
        print("STEP 6: Artifacts Ready")
        print("="*60)
        
        # Prepare final artifacts in state
        artifacts = {
            "success": session.state.get("temp:execution_success", False),
            "code": session.state.get("code", ""),
            "stdout": session.state.get("stdout", ""),
            "stderr": session.state.get("stderr", ""),
            "error": session.state.get("error", ""),
            "plan": session.state.get("plan", ""),
            "intent": session.state.get("intent", ""),
            "iterations": session.state.get("iterations", 0)
        }
        
        session.state["artifacts"] = artifacts
        
        # Yield final event (without is_final_response - ADK determines this automatically)
        yield Event(
            invocation_id=ctx.invocation_id,
            author=self.name,
            actions=EventActions(state_delta={"artifacts": artifacts})
        )
        
        print(f"Success: {artifacts['success']}")
        print(f"Iterations: {artifacts['iterations']}")


# =============================================================================
# MAIN ORCHESTRATION FUNCTION
# =============================================================================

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


# =============================================================================
# ENTRY POINT
# =============================================================================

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