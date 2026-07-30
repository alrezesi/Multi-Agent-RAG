
"""
Evaluation script for the Multi-Agent RAG system.
Runs the pipeline on a test dataset and computes retrieval metrics.
"""

import sys
import json
import logging
import asyncio
from pathlib import Path
from typing import List, Dict, Any, Set

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from src.core.vector_store import VectorStoreManager
from src.core.orchestrator import GatewayOrchestrator
from src.agents.retriever_agent import RetrieverAgent
from src.agents.planner_agent import PlannerAgent
from src.agents.reasoner_agent import ReasonerAgent
from src.agents.answer_agent_local import LocalAnswerAgent
from src.models.schemas import Query
from src.evaluation.metrics import RAGEvaluator

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def ensure_dataset_exists(dataset_path: Path, num_queries: int = 10) -> bool:
    """
    Ensure that a test dataset exists at the given path.
    If not, create a default dataset with sample queries.

    Args:
        dataset_path: Path to the dataset file.
        num_queries: Number of sample queries to generate if file doesn't exist.

    Returns:
        bool: True if dataset exists or was created successfully.
    """
    if dataset_path.exists():
        return True

    logger.warning(f"Test dataset not found: {dataset_path}")
    logger.info("Creating default dataset with sample queries...")

    # Sample queries based on documents in the vector store
    sample_queries = [
        {"query": "هوش مصنوعی چیست؟", "relevant_doc_ids": ["doc_1"]},
        {"query": "تفاوت یادگیری ماشین و یادگیری عمیق چیست؟", "relevant_doc_ids": ["doc_1"]},
        {"query": "مدل BAAI/bge-m3 چیست؟", "relevant_doc_ids": ["doc_2"]},
        {"query": "RAG چیست؟", "relevant_doc_ids": ["doc_5"]},
        {"query": "Chromadb چیست؟", "relevant_doc_ids": ["doc_4"]},
        {"query": "مدل‌های زبان بزرگ چه کاربردی دارند؟", "relevant_doc_ids": ["doc_3"]},
        {"query": "Precision@k یعنی چه؟", "relevant_doc_ids": ["doc_6"]},
        {"query": "یادگیری عمیق چیست؟", "relevant_doc_ids": ["doc_1"]},
        {"query": "سیستم RAG چگونه کار می‌کند؟", "relevant_doc_ids": ["doc_5"]},
        {"query": "چه متریک‌هایی برای ارزیابی سیستم‌های جستجو استفاده می‌شود؟", "relevant_doc_ids": ["doc_6"]}
    ]

    # Take only the requested number of queries
    selected_queries = sample_queries[:num_queries]

    # Save to file
    with open(dataset_path, "w", encoding="utf-8") as f:
        json.dump(selected_queries, f, indent=2, ensure_ascii=False)

    logger.info(f"✅ Default dataset created with {len(selected_queries)} queries at {dataset_path}")
    return True


async def evaluate(limit: int = 10):
    """
    Run the evaluation pipeline on the test dataset.

    Args:
        limit: Number of queries to process. If None, process all.
    """
    logger.info("🚀 Starting RAG System Evaluation...")

    # ----- 1. Initialize Vector Store -----
    logger.info("Initializing Vector Store...")
    vector_store = VectorStoreManager(
        persist_directory="./data/chroma_db",
        reset_db=False
    )

    # ----- 2. Initialize Agents -----
    logger.info("Initializing Agents...")
    retriever = RetrieverAgent(
        name="Retriever_BGE_M3",
        vector_store=vector_store,
        default_top_k=10
    )

    # Planner: Rule-based (no API key) for evaluation consistency
    planner = PlannerAgent(
        name="Planner_RuleBased",
        openrouter_api_key=None
    )

    reasoner = ReasonerAgent(
        name="Reasoner_BGE_CrossEncoder",
        embedding_model_name="BAAI/bge-m3",
        cross_encoder_model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
        similarity_threshold=0.85
    )

    answer = LocalAnswerAgent(
        name="Answer_Gemma2_Local",
        model_name="google/gemma-2-2b-it",
        device="cpu",
        temperature=0.3,
        max_new_tokens=256,
        use_4bit_quantization=True
    )

    orchestrator = GatewayOrchestrator(
        retriever_agent=retriever,
        planner_agent=planner,
        reasoner_agent=reasoner,
        answer_agent=answer
    )

    # ----- 3. Load or Create Test Dataset -----
    dataset_path = Path(__file__).parent.parent / "data" / "test_dataset.json"

    # Ensure dataset exists (create default if missing)
    if not ensure_dataset_exists(dataset_path, num_queries=10):
        logger.error("❌ Failed to create default dataset. Exiting.")
        return

    # Load dataset
    with open(dataset_path, "r", encoding="utf-8") as f:
        all_queries = json.load(f)

    # Apply limit
    if limit:
        test_queries = all_queries[:limit]
    else:
        test_queries = all_queries

    logger.info(f"📊 Loaded {len(test_queries)} test queries (out of {len(all_queries)} total).")

    # ----- 4. Run Evaluations -----
    results = []
    evaluator = RAGEvaluator(k=5)

    for idx, item in enumerate(test_queries, 1):
        query_text = item["query"]
        relevant_ids = set(item.get("relevant_doc_ids", []))

        logger.info(f"Processing query {idx}/{len(test_queries)}: {query_text[:50]}...")

        try:
            # Run the full pipeline
            query = Query(
                user_id="eval_user",
                session_id="eval_session",
                text=query_text,
                metadata={}
            )
            response = await orchestrator.run(query)

            # Get retrieved documents directly from vector store for evaluation
            retrieved_docs = vector_store.search(query_text, top_k=10)
            retrieved_ids = [doc.id for doc in retrieved_docs]

            results.append({
                "query": query_text,
                "retrieved_ids": retrieved_ids,
                "relevant_ids": list(relevant_ids),
                "answer": response.data if response.success else None,
                "success": response.success,
                "error": response.error if not response.success else None
            })

            logger.info(f"✅ Query {idx} completed. Retrieved {len(retrieved_ids)} docs.")

        except Exception as e:
            logger.error(f"❌ Query {idx} failed: {e}")
            results.append({
                "query": query_text,
                "retrieved_ids": [],
                "relevant_ids": list(relevant_ids),
                "answer": None,
                "success": False,
                "error": str(e)
            })

    # ----- 5. Calculate Metrics -----
    logger.info("📊 Calculating evaluation metrics...")
    metrics = evaluator.evaluate_dataset(results)

    # ----- 6. Save Results -----
    output_dir = Path(__file__).parent.parent / "data"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "evaluation_results.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({
            "metrics": metrics,
            "results": results,
            "total_queries": len(test_queries),
            "k": evaluator.k
        }, f, indent=2, ensure_ascii=False)

    logger.info(f"✅ Evaluation results saved to {output_path}")
    logger.info("📊 Summary Metrics:")
    for key, value in metrics.items():
        if isinstance(value, float):
            logger.info(f"  {key}: {value:.4f}")
        else:
            logger.info(f"  {key}: {value}")

    return metrics


# ----- Entry Point -----
if __name__ == "__main__":
    # You can change the limit here to process more or fewer queries.
    # Example: asyncio.run(evaluate(limit=10))   # Process only 10 queries
    #          asyncio.run(evaluate(limit=None)) # Process all queries
    asyncio.run(evaluate(limit=10))