from typing import AsyncGenerator
from google.adk.agents import BaseAgent, LlmAgent
from google.adk.events import Event, EventActions
from google.adk.agents.invocation_context import InvocationContext
from src.config import Config
from src.agents import (
    create_intent_classifier,
    create_planner,
    create_code_generator,
    create_code_fixer
)
from src.knowledge_base import knowledge_base
from src.tools import execute_code_in_sandbox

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
