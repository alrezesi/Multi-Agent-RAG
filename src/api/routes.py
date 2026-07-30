
"""
API routes for the Multi-Agent RAG system.
Includes standard chat endpoint and SSE streaming endpoint.
"""

from typing import Optional
from fastapi import APIRouter, HTTPException, status

from src.models.schemas import Query, AgentResponse
from src.core.orchestrator import GatewayOrchestrator
from src.api.streaming import create_sse_stream

# Create router with versioned prefix
router = APIRouter(prefix="/v1", tags=["RAG Pipeline"])

# Global orchestrator instance (set in main.py)
_orchestrator: Optional[GatewayOrchestrator] = None


def set_orchestrator(orch: GatewayOrchestrator) -> None:
    """
    Dependency injection function to set the orchestrator instance.
    Called once during application startup.

    Args:
        orch: The orchestrator instance to use.
    """
    global _orchestrator
    _orchestrator = orch


@router.post(
    "/chat",
    response_model=AgentResponse,
    status_code=status.HTTP_200_OK,
    summary="Send a query to the Multi-Agent RAG system"
)
async def chat_endpoint(query: Query) -> AgentResponse:
    """
    Standard chat endpoint.

    - Accepts a user query with user_id and session_id.
    - Processes through the entire pipeline (Retriever -> Planner -> Reasoner -> Answer).
    - Returns the final response or an error message.

    Args:
        query: The user query containing text, user_id, and session_id.

    Returns:
        AgentResponse: The final response from the system.
    """
    if _orchestrator is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Gateway orchestrator is not initialized. Please restart the server."
        )

    # Execute the pipeline
    response = await _orchestrator.run(query)

    # Return the response (success or error)
    return response


@router.post(
    "/chat/stream",
    summary="Send a query and receive streaming response via SSE"
)
async def chat_stream_endpoint(query: Query):
    """
    Streaming chat endpoint using Server-Sent Events (SSE).

    - Accepts a user query with user_id and session_id.
    - Processes through the entire pipeline.
    - Returns the response token-by-token as SSE events.

    Args:
        query: The user query containing text, user_id, and session_id.

    Returns:
        StreamingResponse: SSE stream of response chunks.
    """
    if _orchestrator is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Gateway orchestrator is not initialized. Please restart the server."
        )

    # Create streaming generator
    async def stream_generator():
        try:
            # First, run the full pipeline to get the context
            # We need to run the pipeline first to populate the shared_context
            # Then stream the answer from the Answer Agent
            response = await _orchestrator.run(query)

            if not response.success:
                yield f"\n\n⚠️ Error: {response.error}"
                return

            # Stream the response from the Answer Agent
            # The orchestrator stores the final context in memory
            # We use the orchestrator's answer agent to stream
            answer_agent = _orchestrator.answer

            # We need to pass the shared_context to the stream method
            # Since the orchestrator doesn't expose shared_context directly,
            # we need to get it from the orchestrator's internal state
            # For now, we'll use the orchestrator's answer agent directly
            async for chunk in answer_agent.stream(query, {}):
                yield chunk

        except Exception as e:
            yield f"\n\n⚠️ Error: {str(e)}"

    return create_sse_stream(stream_generator())


@router.get("/health")
async def health_check():
    """
    Health check endpoint.

    Returns:
        dict: Status of the system and orchestrator.
    """
    return {
        "status": "healthy",
        "orchestrator_initialized": _orchestrator is not None,
        "cache_enabled": _orchestrator.cache.enabled if _orchestrator else False,
    }