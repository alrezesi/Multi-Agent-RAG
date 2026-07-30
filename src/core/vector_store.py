
import logging
import shutil
from pathlib import Path
from typing import List, Dict, Any, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document as LCDocument

from src.models.schemas import Document

logger = logging.getLogger(__name__)


class VectorStoreManager:
    """
    Manages the vector database using LangChain's Chroma wrapper.
    Uses BAAI/bge-m3 (dimension 1024).

    This implementation supports PERSISTENT storage:
    - By default (reset_db=False), it reuses the existing database.
    - Setting reset_db=True deletes the old database and starts fresh.
    """

    def __init__(
            self,
            persist_directory: str = "./data/chroma_db",
            model_name: str = "BAAI/bge-m3",
            collection_name: str = "rag_documents",
            reset_db: bool = False
    ):
        """
        Initialize the vector store manager.

        Args:
            persist_directory: Directory to persist ChromaDB data (FIXED path).
            model_name: HuggingFace model ID for embeddings.
            collection_name: Name of the Chroma collection.
            reset_db: If True, deletes the existing database on init. Default is False.
        """
        self.persist_directory = Path(persist_directory)
        self.collection_name = collection_name

        # ----- Handle Reset if requested -----
        if reset_db and self.persist_directory.exists():
            logger.warning(f"Resetting database: Deleting {self.persist_directory}...")
            shutil.rmtree(self.persist_directory)
            logger.info("Database deleted successfully.")

        # Create directory if it doesn't exist
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        logger.info(f"Using persistent database path: {self.persist_directory}")

        # ----- Load Embedding Model -----
        logger.info(f"Loading embedding model: {model_name}...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )
        logger.info("Embedding model loaded successfully.")

        # ----- Initialize Chroma Client with Persistent Settings -----
        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory),
            settings=ChromaSettings(anonymized_telemetry=False)
        )

        # ----- Create or Get the Collection -----
        self.vector_store = Chroma(
            collection_name=collection_name,
            embedding_function=self.embeddings,
            client=self.client,
        )

        logger.info(f"ChromaDB initialized. Current document count: {self.count()}")

    # ----- NEW: Property to maintain backward compatibility with existing code -----
    @property
    def db_path(self) -> Path:
        """
        Backward-compatible property that returns the database path.
        This allows code that expects 'db_path' to work without changes.
        """
        return self.persist_directory

    def add_documents(self, documents: List[Dict[str, Any]]) -> None:
        """
        Add documents to the vector store.
        """
        if not documents:
            return

        lc_docs = []
        for doc in documents:
            lc_docs.append(
                LCDocument(
                    page_content=doc["text"],
                    metadata={"id": doc["id"], **doc.get("metadata", {})}
                )
            )

        self.vector_store.add_documents(lc_docs)
        logger.info(f"Successfully added {len(documents)} documents.")

    def search(self, query_text: str, top_k: int = 10) -> List[Document]:
        """
        Perform semantic search using cosine similarity.
        """
        if self.count() == 0:
            logger.warning("Vector store is empty. Please add documents first.")
            return []

        results = self.vector_store.similarity_search_with_score(query_text, k=top_k)

        retrieved_docs = []
        for lc_doc, distance in results:
            similarity_score = 1 - distance
            doc_id = lc_doc.metadata.get("id", f"doc_{hash(lc_doc.page_content)}")
            retrieved_docs.append(
                Document(
                    id=doc_id,
                    text=lc_doc.page_content,
                    metadata=lc_doc.metadata,
                    score=similarity_score
                )
            )

        logger.info(f"Retrieved {len(retrieved_docs)} documents.")
        return retrieved_docs

    def count(self) -> int:
        """Return the number of documents in the vector store."""
        try:
            return self.vector_store._collection.count()
        except Exception:
            return 0

    def as_langchain_retriever(self, search_kwargs: Optional[Dict] = None):
        """Expose as LangChain retriever."""
        if search_kwargs is None:
            search_kwargs = {"k": 10}
        return self.vector_store.as_retriever(search_kwargs=search_kwargs)