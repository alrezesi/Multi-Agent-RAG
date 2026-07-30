
from pydantic_settings import BaseSettings
from pydantic import ConfigDict
from pathlib import Path

class Settings(BaseSettings):
    """
    Application settings loaded from environment variables.
    Uses Pydantic BaseSettings for automatic .env loading.
    """
    # API Keys
    openai_api_key: str

    # Redis
    redis_url: str = "redis://localhost:6379/0"

    # Model configurations
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Paths
    vector_db_path: Path = Path("./data/chroma_db")

    # Logging
    log_level: str = "INFO"

    # Pydantic v2 configuration
    model_config = ConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False
    )

# Single global instance to import everywhere
settings = Settings()