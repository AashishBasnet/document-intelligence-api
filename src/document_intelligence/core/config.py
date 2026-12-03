
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Document Intelligence API"
    app_env: str = "development"
    debug: bool = True

    database_url: str

    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None

    redis_url: str = "redis://localhost:6379/0"

    groq_api_key: str
    groq_model: str = "openai/gpt-oss-20b"

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    upload_dir: str = "uploads"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

settings = Settings()



