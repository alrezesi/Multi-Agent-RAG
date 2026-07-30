
import os
import sys
import logging
import uvicorn
from fastapi import FastAPI
from dotenv import load_dotenv

# Print startup message
print("🚀 Starting Multi-Agent RAG System...")

# Load environment variables from .env file
load_dotenv()

# ----- Configure Logging -----
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)
logger.info("📝 Logging configured.")

# ----- Import Core Components -----
print("📦 Importing core components...")
try:
    from src.core.vector_store import VectorStoreManager
    from src.core.orchestrator import GatewayOrchestrator

    print("✅ Core components imported.")
except Exception as e:
    print(f"❌ Error importing core components: {e}")
    sys.exit(1)

# ----- Import Agents -----
print("📦 Importing agents...")
try:
    from src.agents.retriever_agent import RetrieverAgent
    from src.agents.planner_agent import PlannerAgent
    from src.agents.reasoner_agent import ReasonerAgent
    from src.agents.answer_agent_local import LocalAnswerAgent

    print("✅ Agents imported.")
except Exception as e:
    print(f"❌ Error importing agents: {e}")
    sys.exit(1)

# ----- Import Cache & Memory -----
print("📦 Importing cache and memory...")
try:
    from src.cache.redis_client import RedisCache
    from src.memory.conversation_memory import ConversationMemory

    print("✅ Cache and memory imported.")
except Exception as e:
    print(f"❌ Error importing cache/memory: {e}")
    print("⚠️  Continuing without cache/memory...")


    # Define dummy classes if imports fail
    class RedisCache:
        def __init__(self, *args, **kwargs): self.enabled = False

        def get(self, *args, **kwargs): return None

        def set(self, *args, **kwargs): return False

        def stats(self): return {"enabled": False}

        def clear(self): return False


    class ConversationMemory:
        def __init__(self, *args, **kwargs): pass

        def add(self, *args, **kwargs): pass

        def get(self, *args, **kwargs): return []

        def get_context(self, *args, **kwargs): return ""

        def clear(self, *args, **kwargs): pass

        def stats(self): return {"total_sessions": 0, "total_messages": 0}

        @property
        def max_history(self): return 10

# ----- Import API Routes -----
print("📦 Importing API routes...")
try:
    from src.api.routes import router as rag_router, set_orchestrator

    print("✅ API routes imported.")
except Exception as e:
    print(f"❌ Error importing API routes: {e}")
    sys.exit(1)

# ----------------------------------------------------------------------
# 1. Create the FastAPI Application Instance
# ----------------------------------------------------------------------
print("🏗️  Creating FastAPI application...")
app = FastAPI(
    title="Multi-Agent RAG System",
    description="Professional RAG with Retriever (BGE-M3), Planner (Nemotron 3 Ultra), Reasoner (BGE+CrossEncoder), Answer (Gemma 2 2B - Local)",
    version="1.0.0"
)
logger.info("✅ FastAPI application created.")

# ----------------------------------------------------------------------
# 2. Initialize the Multi-Agent Pipeline
# ----------------------------------------------------------------------
logger.info("🚀 Initializing Multi-Agent RAG Pipeline...")

# ----- Step 2.1: Vector Store (Persistent) -----
logger.info("📂 Initializing Vector Store...")
try:
    vector_store = VectorStoreManager(
        persist_directory="./data/chroma_db",
        reset_db=False
    )
    logger.info(f"✅ Vector Store initialized at: {vector_store.persist_directory}")
    logger.info(f"📊 Total documents: {vector_store.count()}")
except Exception as e:
    logger.error(f"❌ Failed to initialize Vector Store: {e}")
    sys.exit(1)

# ----- Step 2.2: Instantiate Agents -----
logger.info("🤖 Initializing Agents...")

# Retriever: REAL (BGE-M3)
try:
    retriever = RetrieverAgent(
        name="Retriever_BGE_M3",
        vector_store=vector_store,
        default_top_k=10
    )
    logger.info("✅ Retriever Agent initialized (BGE-M3).")
except Exception as e:
    logger.error(f"❌ Failed to initialize Retriever: {e}")
    sys.exit(1)

# Planner: REAL (Nemotron 3 Ultra via OpenRouter - FREE)
try:
    planner = PlannerAgent(
        name="Planner_Nemotron3",
        openrouter_api_key=os.getenv("OPENROUTER_API_KEY"),
        base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        model_name=os.getenv("PLANNER_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free")
    )
    logger.info("✅ Planner Agent initialized (Nemotron 3 Ultra).")
except Exception as e:
    logger.error(f"❌ Failed to initialize Planner: {e}")
    sys.exit(1)

# Reasoner: REAL (BGE-M3 for dedup + Cross-Encoder for rerank)
try:
    reasoner = ReasonerAgent(
        name="Reasoner_BGE_CrossEncoder",
        embedding_model_name=os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3"),
        cross_encoder_model_name=os.getenv("CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
        similarity_threshold=0.85
    )
    logger.info("✅ Reasoner Agent initialized (BGE-M3 + Cross-Encoder).")
except Exception as e:
    logger.error(f"❌ Failed to initialize Reasoner: {e}")
    sys.exit(1)

# Answer: LOCAL (Gemma 2 2B - lightweight, multilingual, good Persian support)
try:
    answer = LocalAnswerAgent(
        name="Answer_Gemma2_Local",
        model_name=os.getenv("ANSWER_MODEL", "google/gemma-2-2b-it"),
        device=os.getenv("DEVICE", "cpu"),
        temperature=float(os.getenv("TEMPERATURE", "0.3")),
        max_new_tokens=int(os.getenv("MAX_TOKENS", "512")),
        use_4bit_quantization=os.getenv("USE_4BIT", "True").lower() == "true"
    )
    logger.info("✅ Answer Agent initialized (Gemma 2 2B - LOCAL).")
except Exception as e:
    logger.error(f"❌ Failed to initialize Answer Agent: {e}")
    sys.exit(1)

# ----- Step 2.3: Initialize Cache and Memory -----
logger.info("💾 Initializing Cache and Memory...")

# Redis Cache
cache_enabled = os.getenv("CACHE_ENABLED", "True").lower() == "true"
try:
    cache = RedisCache(
        redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
        default_ttl=int(os.getenv("CACHE_TTL", "3600")),
        enabled=cache_enabled
    )
    logger.info(f"✅ Redis Cache initialized (enabled: {cache.enabled}).")
except Exception as e:
    logger.warning(f"⚠️ Redis Cache initialization failed: {e}. Cache disabled.")
    cache = RedisCache(enabled=False)

# Conversation Memory
try:
    memory = ConversationMemory(
        max_history=int(os.getenv("MAX_HISTORY", "10"))
    )
    logger.info(f"✅ Conversation Memory initialized (max_history: {memory.max_history}).")
except Exception as e:
    logger.warning(f"⚠️ Memory initialization failed: {e}. Using default.")
    memory = ConversationMemory()

# ----- Step 2.4: Build the Orchestrator (Gateway) -----
logger.info("🔧 Building Gateway Orchestrator...")
try:
    orchestrator = GatewayOrchestrator(
        retriever_agent=retriever,
        planner_agent=planner,
        reasoner_agent=reasoner,
        answer_agent=answer,
        cache=cache,
        memory=memory
    )
    logger.info("✅ Gateway Orchestrator built successfully.")
except Exception as e:
    logger.error(f"❌ Failed to build Orchestrator: {e}")
    sys.exit(1)

# ----- Step 2.5: Inject the orchestrator into the API routes -----
try:
    set_orchestrator(orchestrator)
    logger.info("✅ Orchestrator injected into API routes.")
except Exception as e:
    logger.error(f"❌ Failed to inject orchestrator: {e}")
    sys.exit(1)

# ----------------------------------------------------------------------
# 3. Register API Routes
# ----------------------------------------------------------------------
try:
    app.include_router(rag_router)
    logger.info("✅ API routes registered (prefix: /v1).")
except Exception as e:
    logger.error(f"❌ Failed to register routes: {e}")
    sys.exit(1)


# ----------------------------------------------------------------------
# 4. Health Check Endpoint
# ----------------------------------------------------------------------
@app.get("/health")
async def health_check():
    """
    Health check endpoint to verify the service is running.
    Returns comprehensive system status including cache and memory.
    """
    return {
        "status": "healthy",
        "version": "1.0.0",
        "message": "Multi-Agent RAG is ready! (All features complete)",
        "vector_db_path": str(vector_store.persist_directory),
        "vector_db_documents": vector_store.count(),
        "answer_model": answer.model_name,
        "device": answer.device,
        "cache_enabled": cache.enabled if hasattr(cache, 'enabled') else False,
        "cache_stats": cache.stats() if hasattr(cache, 'stats') and cache.enabled else {"enabled": False},
        "memory_stats": memory.stats() if hasattr(memory, 'stats') else {},
        "agents": {
            "retriever": retriever.name,
            "planner": planner.name,
            "reasoner": reasoner.name,
            "answer": answer.name
        }
    }


# ----------------------------------------------------------------------
# 5. Root Endpoint (Optional welcome message)
# ----------------------------------------------------------------------
@app.get("/")
async def root():
    """
    Root endpoint with basic information and links to documentation.
    """
    return {
        "message": "Welcome to the Multi-Agent RAG System!",
        "docs_url": "/docs",
        "health_url": "/health",
        "version": "1.0.0",
        "features": [
            "Retriever (BGE-M3)",
            "Planner (Nemotron 3 Ultra)",
            "Reasoner (BGE-M3 + Cross-Encoder)",
            "Answer (Gemma 2 2B - Local)",
            "Redis Cache",
            "Conversation Memory",
            "SSE Streaming",
            "Evaluation Framework"
        ]
    }


# ----------------------------------------------------------------------
# 6. Entry point for running directly with Uvicorn
# ----------------------------------------------------------------------
if __name__ == "__main__":
    logger.info("🔥 Starting Uvicorn server on http://0.0.0.0:8000")
    logger.info("📚 API Documentation available at http://0.0.0.0:8000/docs")
    logger.info("🏥 Health Check available at http://0.0.0.0:8000/health")
    try:
        uvicorn.run(
            "main:app",
            host="0.0.0.0",
            port=8000,
            reload=False,  # Disable reload to avoid issues
            log_level="info"
        )
    except KeyboardInterrupt:
        logger.info("🛑 Server stopped by user.")
    except Exception as e:
        logger.error(f"❌ Server error: {e}")
        sys.exit(1)