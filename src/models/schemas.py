# src/models/schemas.py
from typing import Optional, List, Dict, Any
from datetime import datetime
from pydantic import BaseModel, Field

# ---------- Input Layer (Phase 1) ----------
class Query(BaseModel):
    """
    Represents the incoming user query.
    This is the standard input for all agents.
    """
    user_id: str = Field(..., description="Unique identifier for the user")
    session_id: str = Field(..., description="Unique identifier for the chat session")
    text: str = Field(..., description="The actual user prompt/question")
    metadata: Optional[Dict[str, Any]] = Field(
        default_factory=dict,
        description="Extra flags or filters (e.g., top_k, language)"
    )

# ---------- Retrieval Layer (Phase 1) ----------
class Document(BaseModel):
    """
    Represents a single document retrieved from the vector database.
    """
    id: str = Field(..., description="Unique document ID")
    text: str = Field(..., description="The main content of the document")
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Source, date, author, or other metadata"
    )
    score: Optional[float] = Field(
        default=None,
        description="Similarity score (cosine or cross-encoder)"
    )

# ---------- Context Layer (Phase 1 - for Reasoner & Answer) ----------
class Context(BaseModel):
    """
    The consolidated context passed from Reasoner to Answer Agent.
    Contains the final filtered and merged documents.
    """
    documents: List[Document] = Field(
        default_factory=list,
        description="Final list of selected documents"
    )
    combined_text: str = Field(
        default="",
        description="Merged text content for the LLM prompt"
    )
    total_tokens_estimate: Optional[int] = Field(
        default=None,
        description="Approximate token count for cost management"
    )

# ---------- Memory Layer (Phase 1) ----------
class MemoryEntry(BaseModel):
    """
    Standard format for storing any type of memory (Conversation, Session, Long-term).
    """
    key: str = Field(..., description="Unique key, e.g., user_id:summary")
    value: Any = Field(..., description="The actual stored data (string, list, dict)")
    memory_type: str = Field(
        ...,
        description="Type: 'conversation', 'session', or 'long_term'"
    )
    timestamp: datetime = Field(
        default_factory=datetime.now,
        description="Creation time of this entry"
    )


# ---------- Planner Output Contract ----------
class PlanOutput(BaseModel):
    """
    Standardized output format for the Planner Agent.
    This tells the Reasoner exactly which documents to keep.

    Attributes:
        num_docs_needed: Number of top documents to pass to the Answer Agent (0 to 10)
        reasoning: Human-readable explanation for debugging and transparency
        filters: Optional metadata filters for future extensions
        decision_source: 'llm' or 'rule_based' - essential for monitoring and cost management
    """
    num_docs_needed: int = Field(
        default=3,
        ge=0,
        le=10,
        description="Optimal number of documents to keep. 0 means no docs available."
    )
    reasoning: str = Field(
        default="",
        description="Brief explanation of why this number was chosen."
    )
    filters: Optional[Dict[str, str]] = Field(
        default=None,
        description="Optional metadata filters (e.g., {'category': 'science'})."
    )
    decision_source: str = Field(
        default="rule_based",
        description="Decision method: 'llm' for AI-based, 'rule_based' for heuristics."
    )

# ---------- Output Layer (Phase 1 - Standard for ALL Agents) ----------
class AgentResponse(BaseModel):
    """
    Standard output format for EVERY agent in the pipeline.
    Each agent fills this and passes it to the next or back to the user.
    """
    agent_name: str = Field(..., description="Name of the agent that produced this response")
    success: bool = Field(..., description="Whether the agent executed successfully")
    data: Optional[Any] = Field(
        default=None,
        description="Main output data (could be list of docs, PlanOutput, or final text)"
    )
    error: Optional[str] = Field(
        default=None,
        description="Error message if success is False"
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Extra info like processing time, token usage, or decision_source"
    )