from google.adk.agents import LlmAgent
from google.adk.models import LiteLlm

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
