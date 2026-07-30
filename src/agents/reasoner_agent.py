
import asyncio
import logging
from typing import Dict, Any, Optional, List, Set

import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder

from src.agents.base import BaseAgent
from src.models.schemas import Query, AgentResponse, Document, Context

logger = logging.getLogger(__name__)


class ReasonerAgent(BaseAgent):
    """
    The Reasoning Agent is responsible for:
    1. Filtering: Keeping only the number of docs specified by the Planner.
    2. Deduplication: Removing semantically similar documents (using embeddings).
    3. Reranking: Re-scoring documents using a Cross-Encoder for higher precision.
    4. Merging: Combining the selected docs into a single context string.

    This ensures the Answer Agent receives the most relevant and diverse information.
    """

    def __init__(
            self,
            name: str,
            embedding_model_name: str = "BAAI/bge-m3",
            cross_encoder_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
            similarity_threshold: float = 0.85,
    ):
        """
        Initialize the Reasoner Agent with embedding and cross-encoder models.

        Args:
            name: Agent name.
            embedding_model_name: Model used for semantic deduplication.
            cross_encoder_model_name: Model used for re-ranking query-document pairs.
            similarity_threshold: Cosine similarity threshold for dedup (docs above this are considered duplicates).
        """
        super().__init__(name)

        self.similarity_threshold = similarity_threshold

        # Load the embedding model for deduplication (same as Retriever for consistency)
        logger.info(f"Loading embedding model for dedup: {embedding_model_name}...")
        self.embedding_model = SentenceTransformer(embedding_model_name, device="cpu")
        logger.info("Embedding model loaded successfully.")

        # Load the Cross-Encoder for re-ranking (small and fast)
        logger.info(f"Loading cross-encoder model: {cross_encoder_model_name}...")
        self.cross_encoder = CrossEncoder(cross_encoder_model_name, device="cpu")
        logger.info("Cross-encoder model loaded successfully.")

    def _deduplicate_documents(self, documents: List[Document]) -> List[Document]:
        """
        Remove semantically similar documents based on cosine similarity of their embeddings.

        Steps:
        1. Filter out documents with duplicate IDs (exact duplicates).
        2. Compute embeddings for all remaining documents.
        3. Iterate through sorted (by score) documents.
        4. Keep a doc if it is NOT too similar (> threshold) to any already kept doc.
        """
        if not documents:
            return []

        # 1. Exact dedup by ID
        seen_ids: Set[str] = set()
        unique_docs = []
        for doc in documents:
            if doc.id not in seen_ids:
                seen_ids.add(doc.id)
                unique_docs.append(doc)

        if len(unique_docs) <= 1:
            return unique_docs

        # 2. Sort by original score (descending) so higher quality docs are preferred
        unique_docs.sort(key=lambda d: d.score or 0.0, reverse=True)

        # 3. Compute embeddings for all docs
        texts = [doc.text for doc in unique_docs]
        embeddings = self.embedding_model.encode(
            texts,
            normalize_embeddings=True,  # Crucial for cosine similarity
            show_progress_bar=False,
        )

        # 4. Semantic deduplication
        kept_indices = []
        for i in range(len(unique_docs)):
            is_duplicate = False
            for j in kept_indices:
                # Compute cosine similarity between current doc and a kept doc
                similarity = np.dot(embeddings[i], embeddings[j])
                if similarity > self.similarity_threshold:
                    is_duplicate = True
                    break
            if not is_duplicate:
                kept_indices.append(i)

        # Return the deduplicated list (preserving sort order)
        result = [unique_docs[i] for i in kept_indices]
        logger.info(f"Deduplication: Removed {len(unique_docs) - len(result)} duplicate documents.")
        return result

    def _rerank_documents(self, query_text: str, documents: List[Document]) -> List[Document]:
        """
        Re-rank documents using a Cross-Encoder.
        Cross-Encoder takes (query, document) pairs and outputs a relevance score.
        This is significantly more accurate than cosine similarity.
        """
        if not documents:
            return []

        # Prepare pairs for the cross-encoder
        pairs = [[query_text, doc.text] for doc in documents]

        # Get scores (higher is better)
        scores = self.cross_encoder.predict(pairs)

        # Update document scores with the new cross-encoder scores
        for doc, score in zip(documents, scores):
            doc.score = float(score)  # Cross-encoder scores are usually between 0 and 1

        # Sort by the new scores (descending)
        documents.sort(key=lambda d: d.score or 0.0, reverse=True)

        logger.info(f"Reranking complete. Top score: {documents[0].score if documents else 0}")
        return documents

    async def process(self, query: Query, shared_context: Optional[Dict[str, Any]] = None) -> AgentResponse:
        """
        Main execution logic for the Reasoner Agent.
        """
        try:
            # 1. Extract data from shared_context
            retrieved_docs_raw = shared_context.get("retrieved_docs", [])
            num_docs_needed = shared_context.get("num_docs_needed", 3)

            if not retrieved_docs_raw:
                logger.warning("No documents found in shared_context.")
                empty_context = Context(documents=[], combined_text="")
                return AgentResponse(
                    agent_name=self.name,
                    success=True,
                    data=empty_context.model_dump(),
                    metadata={"num_docs": 0, "context_length": 0}
                )

            # Convert raw dicts back to Document objects
            documents = [Document(**doc) for doc in retrieved_docs_raw]

            # 2. Filter: Keep only the top N documents recommended by the Planner
            # Ensure we don't go out of bounds
            num_docs_needed = min(num_docs_needed, len(documents))
            filtered_docs = documents[:num_docs_needed]

            logger.info(f"Filtering: Kept top {len(filtered_docs)} out of {len(documents)} docs.")

            # 3. Deduplicate: Remove semantically similar documents
            # We run this CPU-bound task in a thread to avoid blocking the async loop
            deduped_docs = await asyncio.to_thread(
                self._deduplicate_documents,
                filtered_docs
            )

            # 4. Rerank: Use Cross-Encoder for precise scoring
            # This is also CPU-heavy, so we run it in a thread
            reranked_docs = await asyncio.to_thread(
                self._rerank_documents,
                query.text,
                deduped_docs
            )

            # 5. Merge: Create the final combined context
            combined_text = ""
            for i, doc in enumerate(reranked_docs, 1):
                combined_text += f"[Document {i}]:\n{doc.text}\n\n"

            context = Context(
                documents=reranked_docs,
                combined_text=combined_text.strip(),
                total_tokens_estimate=len(combined_text) // 4  # Rough estimate
            )

            # 6. Update shared_context for the Answer Agent
            if shared_context is not None:
                shared_context["final_context"] = context.model_dump()
                shared_context["final_docs"] = [doc.model_dump() for doc in reranked_docs]

            logger.info(f"Reasoner finished. Final context length: {len(combined_text)} chars.")

            return AgentResponse(
                agent_name=self.name,
                success=True,
                data=context.model_dump(),
                metadata={
                    "initial_docs": len(documents),
                    "filtered_to": len(filtered_docs),
                    "deduped_to": len(deduped_docs),
                    "final_docs": len(reranked_docs),
                    "context_tokens": context.total_tokens_estimate
                }
            )

        except Exception as e:
            logger.exception(f"ReasonerAgent crashed: {str(e)}")
            return AgentResponse(
                agent_name=self.name,
                success=False,
                error=f"Reasoning failed: {str(e)}"
            )