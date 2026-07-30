# src/evaluation/metrics.py
"""
Evaluation metrics for RAG system.
Calculates Precision@k, Recall@k, MRR, and Hit Rate.
"""
import logging
from typing import List, Set, Dict, Any
import numpy as np

logger = logging.getLogger(__name__)


class RAGEvaluator:
    """
    Evaluates the performance of the RAG system using standard retrieval metrics.
    """

    def __init__(self, k: int = 5):
        """
        Initialize the evaluator.

        Args:
            k: The number of top documents to consider (for Precision@k, Recall@k, etc.)
        """
        self.k = k

    def precision_at_k(
        self,
        retrieved_ids: List[str],
        relevant_ids: Set[str],
        k: int
    ) -> float:
        """
        Calculate Precision@k: What proportion of the top-k retrieved docs are relevant?

        Args:
            retrieved_ids: List of retrieved document IDs (ordered by score).
            relevant_ids: Set of document IDs that are truly relevant.
            k: Number of top documents to consider.

        Returns:
            float: Precision@k value (0.0 to 1.0)
        """
        if k <= 0:
            return 0.0
        top_k = retrieved_ids[:k]
        relevant_in_top_k = sum(1 for doc_id in top_k if doc_id in relevant_ids)
        return relevant_in_top_k / min(k, len(retrieved_ids)) if retrieved_ids else 0.0

    def recall_at_k(
        self,
        retrieved_ids: List[str],
        relevant_ids: Set[str],
        k: int
    ) -> float:
        """
        Calculate Recall@k: What proportion of all relevant docs were found in top-k?

        Args:
            retrieved_ids: List of retrieved document IDs (ordered by score).
            relevant_ids: Set of document IDs that are truly relevant.
            k: Number of top documents to consider.

        Returns:
            float: Recall@k value (0.0 to 1.0)
        """
        if not relevant_ids:
            return 1.0  # No relevant docs = perfect recall
        top_k = retrieved_ids[:k]
        relevant_found = sum(1 for doc_id in top_k if doc_id in relevant_ids)
        return relevant_found / len(relevant_ids)

    def mrr(self, retrieved_ids: List[str], relevant_ids: Set[str]) -> float:
        """
        Calculate Mean Reciprocal Rank (MRR).
        MRR = 1 / rank of the first relevant document.

        Args:
            retrieved_ids: List of retrieved document IDs (ordered by score).
            relevant_ids: Set of document IDs that are truly relevant.

        Returns:
            float: MRR value (0.0 to 1.0)
        """
        for idx, doc_id in enumerate(retrieved_ids, start=1):
            if doc_id in relevant_ids:
                return 1.0 / idx
        return 0.0

    def hit_rate(self, retrieved_ids: List[str], relevant_ids: Set[str], k: int) -> float:
        """
        Calculate Hit Rate: Whether at least one relevant document appears in top-k.

        Args:
            retrieved_ids: List of retrieved document IDs (ordered by score).
            relevant_ids: Set of document IDs that are truly relevant.
            k: Number of top documents to consider.

        Returns:
            float: Hit Rate (1.0 if hit, 0.0 if miss)
        """
        top_k = retrieved_ids[:k]
        return 1.0 if any(doc_id in relevant_ids for doc_id in top_k) else 0.0

    def evaluate_single_query(
        self,
        retrieved_ids: List[str],
        relevant_ids: Set[str],
        k: int = None
    ) -> Dict[str, float]:
        """
        Evaluate a single query with all metrics.

        Args:
            retrieved_ids: List of retrieved document IDs (ordered by score).
            relevant_ids: Set of document IDs that are truly relevant.
            k: Number of top documents to consider. If None, uses self.k.

        Returns:
            Dict[str, float]: Dictionary with all metrics.
        """
        k = k or self.k

        # If no retrieved IDs, all metrics are 0 (or 0 for MRR)
        if not retrieved_ids:
            return {
                f"precision@{k}": 0.0,
                f"recall@{k}": 0.0,
                "mrr": 0.0,
                f"hit_rate@{k}": 0.0,
                "num_retrieved": 0,
                "num_relevant": len(relevant_ids)
            }

        return {
            f"precision@{k}": self.precision_at_k(retrieved_ids, relevant_ids, k),
            f"recall@{k}": self.recall_at_k(retrieved_ids, relevant_ids, k),
            "mrr": self.mrr(retrieved_ids, relevant_ids),
            f"hit_rate@{k}": self.hit_rate(retrieved_ids, relevant_ids, k),
            "num_retrieved": len(retrieved_ids),
            "num_relevant": len(relevant_ids)
        }

    def evaluate_dataset(
        self,
        results: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Evaluate a whole dataset of queries.

        Args:
            results: List of dictionaries, each containing:
                - retrieved_ids: List of retrieved document IDs
                - relevant_ids: Set of relevant document IDs

        Returns:
            Dict: Aggregated metrics across all queries.
        """
        if not results:
            return {"error": "No results provided"}

        all_metrics = {}
        total_queries = len(results)

        # Initialize accumulators
        precision_sum = 0.0
        recall_sum = 0.0
        mrr_sum = 0.0
        hit_sum = 0.0
        total_retrieved = 0
        total_relevant = 0

        for item in results:
            retrieved_ids = item.get("retrieved_ids", [])
            relevant_ids = set(item.get("relevant_ids", []))
            metrics = self.evaluate_single_query(retrieved_ids, relevant_ids)

            precision_sum += metrics[f"precision@{self.k}"]
            recall_sum += metrics[f"recall@{self.k}"]
            mrr_sum += metrics["mrr"]
            hit_sum += metrics[f"hit_rate@{self.k}"]
            total_retrieved += metrics["num_retrieved"]
            total_relevant += metrics["num_relevant"]

        return {
            f"avg_precision@{self.k}": precision_sum / total_queries,
            f"avg_recall@{self.k}": recall_sum / total_queries,
            "avg_mrr": mrr_sum / total_queries,
            f"avg_hit_rate@{self.k}": hit_sum / total_queries,
            "total_queries": total_queries,
            "total_retrieved_docs": total_retrieved,
            "total_relevant_docs": total_relevant,
            "k": self.k
        }