
import asyncio
from typing import Dict, Any, Optional

from src.agents.base import BaseAgent
from src.models.schemas import Query, AgentResponse


class MockRetriever(BaseAgent):
    """
    A dummy retriever that simulates fetching documents.
    Used ONLY for testing the orchestration flow.
    """

    async def process(self, query: Query, shared_context: Optional[Dict[str, Any]] = None) -> AgentResponse:
        # Simulate network/database latency
        await asyncio.sleep(0.1)

        # Fake documents
        fake_docs = [
            {"id": "doc_1", "text": "This is the first relevant document about AI.", "score": 0.95},
            {"id": "doc_2", "text": "This is the second relevant document about Machine Learning.", "score": 0.88},
            {"id": "doc_3", "text": "This is an irrelevant document about cooking.", "score": 0.12}
        ]

        return AgentResponse(
            agent_name=self.name,
            success=True,
            data=fake_docs,  # Store raw docs in data
            metadata={"retrieved_docs": fake_docs, "total_retrieved": 3}
        )


class MockPlanner(BaseAgent):
    """
    A dummy planner that decides how many docs are needed.
    """

    async def process(self, query: Query, shared_context: Optional[Dict[str, Any]] = None) -> AgentResponse:
        await asyncio.sleep(0.05)

        # Simple logic: if query contains "short", use fewer docs
        if "short" in query.text.lower():
            num_docs = 1
        else:
            num_docs = 2

        return AgentResponse(
            agent_name=self.name,
            success=True,
            data={"num_docs_needed": num_docs},
            metadata={"planned_docs": num_docs}
        )


class MockReasoner(BaseAgent):
    """
    A dummy reasoner that merges and scores (filters the list).
    """

    async def process(self, query: Query, shared_context: Optional[Dict[str, Any]] = None) -> AgentResponse:
        await asyncio.sleep(0.1)

        # Get docs from shared context (written by MockRetriever)
        retrieved = shared_context.get("retrieved_docs", [])
        # Keep only docs with score > 0.5 (simulate filtering)
        filtered_docs = [doc for doc in retrieved if doc.get("score", 0) > 0.5]

        return AgentResponse(
            agent_name=self.name,
            success=True,
            data=filtered_docs,
            metadata={"final_docs": filtered_docs, "filtered_count": len(filtered_docs)}
        )


class MockAnswer(BaseAgent):
    """
    A dummy answer agent that generates a mock response.
    """

    async def process(self, query: Query, shared_context: Optional[Dict[str, Any]] = None) -> AgentResponse:
        await asyncio.sleep(0.2)

        # Simulate generating a response based on the final docs
        final_docs = shared_context.get("final_docs", [])
        doc_texts = [doc["text"] for doc in final_docs]

        fake_answer = f"Based on the retrieved documents: {', '.join(doc_texts)}. This is a mock answer for your query: '{query.text}'."

        return AgentResponse(
            agent_name=self.name,
            success=True,
            data=fake_answer,
            metadata={"answer_length": len(fake_answer), "source_docs": len(final_docs)}
        )