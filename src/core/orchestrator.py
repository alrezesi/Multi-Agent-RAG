
"""
Gateway Orchestrator - Main orchestrator for the Multi-Agent RAG pipeline.
Sequentially executes: Retriever -> Planner -> Reasoner -> Answer Agent.
"""

import logging
from typing import Dict, Any, Optional

from src.models.schemas import Query, AgentResponse
from src.agents.base import BaseAgent
from src.cache.redis_client import RedisCache
from src.memory.conversation_memory import ConversationMemory

logger = logging.getLogger(__name__)


class GatewayOrchestrator:
    """
    The main orchestrator for the multi-agent RAG pipeline.

    Responsibilities:
    1. Sequentially execute agents: Retriever -> Planner -> Reasoner -> Answer
    2. Check cache before processing (if enabled)
    3. Store conversation history in memory (if enabled)
    4. Cache responses after generation (if enabled)
    5. Handle errors gracefully and provide fallback responses
    """

    def __init__(
            self,
            retriever_agent: BaseAgent,
            planner_agent: BaseAgent,
            reasoner_agent: BaseAgent,
            answer_agent: BaseAgent,
            cache: Optional[RedisCache] = None,
            memory: Optional[ConversationMemory] = None,
    ):
        """
        Initialize the orchestrator with agents and optional components.

        Args:
            retriever_agent: Agent responsible for semantic search.
            planner_agent: Agent responsible for deciding how many docs to use.
            reasoner_agent: Agent responsible for merging, dedup, and scoring.
            answer_agent: Agent responsible for generating the final output.
            cache: Optional Redis cache for storing responses.
            memory: Optional conversation memory for maintaining context.
        """
        self.retriever = retriever_agent
        self.planner = planner_agent
        self.reasoner = reasoner_agent
        self.answer = answer_agent

        # Initialize cache and memory with defaults if not provided
        self.cache = cache or RedisCache(enabled=False)
        self.memory = memory or ConversationMemory()

        logger.info("✅ Gateway Orchestrator initialized.")
        logger.info(f"   Cache enabled: {self.cache.enabled}")
        logger.info(f"   Memory max history: {self.memory.max_history}")

    async def run(self, query: Query) -> AgentResponse:
        """
        Execute the full RAG pipeline in sequence.

        Steps:
        1. Check cache for existing response (if enabled)
        2. Add conversation context to query (if memory enabled)
        3. Execute Retriever -> Planner -> Reasoner -> Answer
        4. Store response in memory (if enabled)
        5. Cache response for future use (if enabled)

        Args:
            query: The standardized user query.

        Returns:
            AgentResponse: The final response or an error.
        """
        # Store original query text for caching
        original_query_text = query.text
        user_id = query.user_id
        session_id = query.session_id

        # ----- Step 1: Check Cache -----
        if self.cache.enabled:
            cached_response = self.cache.get(original_query_text, user_id)
            if cached_response:
                logger.info(f"✅ Cache HIT for: {original_query_text[:30]}...")
                return AgentResponse(**cached_response)
            else:
                logger.info(f"❌ Cache MISS for: {original_query_text[:30]}...")

        # ----- Step 2: Add Conversation Context -----
        if self.memory:
            context_str = self.memory.get_context(session_id, limit=3)
            if context_str:
                # Prepend conversation context to the query
                modified_query_text = f"{context_str}\n\nUser: {original_query_text}"
                # Create a new query with the modified text
                query = Query(
                    user_id=query.user_id,
                    session_id=query.session_id,
                    text=modified_query_text,
                    metadata=query.metadata
                )
                logger.info(f"✅ Added conversation context to query.")

        # ----- Step 3: Execute Pipeline -----
        shared_context: Dict[str, Any] = {}

        try:
            # Stage 1: Retriever (Semantic Search)
            logger.info(f"Gateway: Starting Retriever for query: {query.text[:50]}...")
            retriever_response = await self.retriever.process(query, shared_context)
            if not retriever_response.success:
                logger.error(f"Retriever failed: {retriever_response.error}")
                return retriever_response
            shared_context.update(retriever_response.metadata)
            logger.info("Gateway: Retriever completed successfully.")

            # Stage 2: Planner (Determine Context Size)
            logger.info("Gateway: Starting Planner...")
            planner_response = await self.planner.process(query, shared_context)
            if not planner_response.success:
                logger.error(f"Planner failed: {planner_response.error}")
                return planner_response
            shared_context.update(planner_response.metadata)
            logger.info("Gateway: Planner completed successfully.")

            # Stage 3: Reasoner (Merge, Deduplicate, Rerank)
            logger.info("Gateway: Starting Reasoner...")
            reasoner_response = await self.reasoner.process(query, shared_context)
            if not reasoner_response.success:
                logger.error(f"Reasoner failed: {reasoner_response.error}")
                return reasoner_response
            shared_context.update(reasoner_response.metadata)
            logger.info("Gateway: Reasoner completed successfully.")

            # Stage 4: Answer (Generate Final Response)
            logger.info("Gateway: Starting Answer Agent...")
            answer_response = await self.answer.process(query, shared_context)
            if not answer_response.success:
                logger.error(f"Answer Agent failed: {answer_response.error}")
                return answer_response
            logger.info("Gateway: Answer Agent completed successfully. Pipeline finished.")

            # ----- Step 4: Store in Memory -----
            if self.memory and answer_response.success:
                # Store user query (original, without context)
                self.memory.add(session_id, "user", original_query_text)
                # Store assistant response
                self.memory.add(session_id, "assistant", answer_response.data)
                logger.info("✅ Stored conversation in memory.")

            # ----- Step 5: Cache Response -----
            if self.cache.enabled and answer_response.success:
                self.cache.set(original_query_text, answer_response.model_dump(), user_id)
                logger.info("✅ Cached response for future use.")

            return answer_response

        except Exception as e:
            # Catch any unexpected crashes
            logger.exception("Gateway orchestrator crashed due to an unexpected error.")
            return AgentResponse(
                agent_name="Gateway",
                success=False,
                error=f"Pipeline orchestration failed: {str(e)}"
            )

    def get_memory_stats(self) -> dict:
        """
        Get conversation memory statistics.

        Returns:
            dict: Memory statistics.
        """
        if self.memory:
            return self.memory.stats()
        return {"memory_enabled": False}

    def get_cache_stats(self) -> dict:
        """
        Get cache statistics.

        Returns:
            dict: Cache statistics.
        """
        if self.cache:
            return self.cache.stats()
        return {"cache_enabled": False}

    def clear_memory(self, session_id: Optional[str] = None) -> bool:
        """
        Clear conversation memory.

        Args:
            session_id: If provided, clear only that session. If None, clear all.

        Returns:
            bool: True if successful.
        """
        if not self.memory:
            return False

        if session_id:
            self.memory.clear(session_id)
            return True

        # Clear all sessions
        # Note: This is not directly supported, so we clear each session individually
        # For now, we'll just clear the current session
        return False

    def clear_cache(self) -> bool:
        """
        Clear all cached responses.

        Returns:
            bool: True if successful.
        """
        if self.cache:
            return self.cache.clear()
        return False