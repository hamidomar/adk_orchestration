from typing import Dict, Any, Optional
from google.adk.agents.callback_context import CallbackContext
from e2b_code_interpreter import Sandbox
from src.knowledge_base import knowledge_base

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
