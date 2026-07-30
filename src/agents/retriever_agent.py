
import logging
from typing import Dict, Any, Optional
import asyncio

from src.agents.base import BaseAgent
from src.models.schemas import Query, AgentResponse
from src.core.vector_store import VectorStoreManager

logger = logging.getLogger(__name__)


class RetrieverAgent(BaseAgent):
    """
    The real Retriever Agent that uses semantic search (BGE-M3 embeddings).
    Connects to ChromaDB to find the most relevant documents for the user's query.
    """

    def __init__(self, name: str, vector_store: VectorStoreManager, default_top_k: int = 10):
        """
        Initialize the retriever with a vector store instance.

        Args:
            name: Agent name (e.g., 'Retriever').
            vector_store: The initialized VectorStoreManager.
            default_top_k: Number of documents to retrieve by default.
        """
        super().__init__(name)
        self.vector_store = vector_store
        self.default_top_k = default_top_k

    async def process(self, query: Query, shared_context: Optional[Dict[str, Any]] = None) -> AgentResponse:
        """
        Execute the retrieval process.
        Takes the user query, searches the vector DB, and stores results in shared_context.
        """
        try:
            # Determine the number of documents to fetch
            # We can optionally let the query metadata override the default
            top_k = query.metadata.get("top_k", self.default_top_k)

            # ChromaDB's search is CPU-bound (embedding calculation).
            # We use asyncio.to_thread to prevent blocking FastAPI's event loop.
            logger.info(f"RetrieverAgent: Searching for top {top_k} documents...")
            retrieved_docs = await asyncio.to_thread(
                self.vector_store.search,
                query.text,
                top_k
            )

            # Store the results in the shared_context for the next agents (Planner, Reasoner)
            if shared_context is not None:
                shared_context["retrieved_docs"] = [doc.model_dump() for doc in retrieved_docs]
                shared_context["retrieval_scores"] = {doc.id: doc.score for doc in retrieved_docs}

            # Build the response
            return AgentResponse(
                agent_name=self.name,
                success=True,
                data=retrieved_docs,  # The actual list of Document objects
                metadata={
                    "num_retrieved": len(retrieved_docs),
                    "top_k_used": top_k,
                    "vector_db_count": self.vector_store.count()
                }
            )

        except Exception as e:
            logger.exception(f"RetrieverAgent failed: {str(e)}")
            return AgentResponse(
                agent_name=self.name,
                success=False,
                error=f"Retrieval failed: {str(e)}"
            )