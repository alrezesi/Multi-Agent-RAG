
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any

# Import the schemas we just created
from src.models.schemas import Query, AgentResponse


class BaseAgent(ABC):
    """
    Abstract Base Class for all RAG agents.
    Enforces a strict input -> output contract for the entire pipeline.
    """

    def __init__(self, name: str):
        """
        Initialize the agent with a human-readable name.

        Args:
            name (str): Name of the agent (e.g., 'Retriever', 'Planner')
        """
        self.name = name

    @abstractmethod
    async def process(self, query: Query, shared_context: Optional[Dict[str, Any]] = None) -> AgentResponse:
        """
        The main execution logic of the agent. Must be implemented by all subclasses.

        Args:
            query (Query): Standardized user query object.
            shared_context (Optional[Dict]): A mutable dictionary passed between agents
                                             to share state (e.g., retrieved docs, plans).

        Returns:
            AgentResponse: Standardized response containing results or errors.
        """
        pass

    # Making the agent callable for easier chaining (e.g., agent(query))
    async def __call__(self, query: Query, shared_context: Optional[Dict[str, Any]] = None) -> AgentResponse:
        """
        Allows the agent instance to be called directly.
        """
        return await self.process(query, shared_context)