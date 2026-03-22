from functools import lru_cache
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

import os
from pathlib import Path

# Load .env from backend directory accurately
env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=env_path)


class Settings(BaseSettings):
    # API keys - Google (required for default setup)
    GOOGLE_API_KEY: Optional[str] = Field(None, description="Google Gemini API key")
    PINECONE_API_KEY: str = Field(..., description="Pinecone API key")
    
    # Optional API keys for alternative embedding providers
    OPENAI_API_KEY: Optional[str] = Field(None, description="OpenAI API key")
    COHERE_API_KEY: Optional[str] = Field(None, description="Cohere API key")
    
    # LangSmith (Tracing)
    LANGSMITH_TRACING: bool = Field(False, description="Enable LangSmith tracing")
    LANGSMITH_ENDPOINT: str = Field("https://api.smith.langchain.com", description="LangSmith endpoint")
    LANGSMITH_API_KEY: Optional[str] = Field(None, description="LangSmith API key")
    LANGSMITH_PROJECT: str = Field("default", description="LangSmith project name")

    # Pinecone
    PINECONE_ENVIRONMENT: str = Field("gcp-starter", description="Pinecone environment name")
    PINECONE_INDEX_NAME: str = Field("rag-documents", description="Pinecone index name")
    PINECONE_DIMENSION: Optional[int] = Field(None, description="Embedding dimension (auto-detected if not set)")

    # Chunking
    CHUNK_SIZE: int = Field(1000, description="Characters per chunk")
    CHUNK_OVERLAP: int = Field(200, description="Overlap between chunks")
    USE_SEMANTIC_CHUNKING: bool = Field(False, description="Use semantic chunking instead of recursive character splitting")
    SEMANTIC_CHUNKING_THRESHOLD: float = Field(0.95, description="Breakpoint threshold percentile for semantic chunking")

    # Retrieval
    TOP_K: int = Field(4, description="Number of chunks to retrieve for each query")

    # LLM
    MODEL_NAME: str = Field("gemini-1.5-flash", description="LLM model for generation")
    TEMPERATURE: float = Field(0.7, description="LLM temperature")
    
    # Embedding Configuration (New!)
    EMBEDDING_PROVIDER: str = Field(
        "google", 
        description="Embedding provider: google, openai, cohere, or local"
    )
    EMBEDDING_MODEL_NAME: str = Field(
        "gemini-embedding-001", 
        description="Embedding model name/identifier"
    )
    EMBEDDING_DIMENSION: Optional[int] = Field(
        None, 
        description="Custom embedding dimension (for models that support it, e.g., MRL)"
    )
    EMBEDDING_DEVICE: str = Field(
        "cpu", 
        description="Device for local embeddings: cpu, cuda, or mps"
    )

    # Reranker Configuration (New!)
    USE_RERANKER: bool = Field(False, description="Enable Cohere Reranker")
    RERANKER_MODEL: str = Field("rerank-english-v3.0", description="Cohere reranker model name")
    RERANKER_TOP_N: int = Field(3, description="Number of results to return after reranking")
    RERANK_RETRIEVE_COUNT: int = Field(15, description="Initial number of documents to retrieve for reranking")

    
    def get_embedding_api_key(self) -> Optional[str]:
        """Get the API key for the selected embedding provider"""
        provider = self.EMBEDDING_PROVIDER.lower().strip()
        
        if provider == "google":
            return self.GOOGLE_API_KEY
        elif provider == "openai":
            return self.OPENAI_API_KEY
        elif provider == "cohere":
            return self.COHERE_API_KEY
        elif provider == "local":
            return None  # Local models don't need API key
        else:
            return None
    
    def get_pinecone_dimension(self) -> int:
        """
        Get the dimension for Pinecone index.
        Priority:
        1. PINECONE_DIMENSION (if explicitly set)
        2. EMBEDDING_DIMENSION (if custom dimension specified)
        3. Auto-detect from model (via embeddings_factory)
        """
        if self.PINECONE_DIMENSION:
            return self.PINECONE_DIMENSION
        
        if self.EMBEDDING_DIMENSION:
            return self.EMBEDDING_DIMENSION
        
        # Auto-detect from model
        try:
            from embeddings_factory import get_embedding_dimension
            return get_embedding_dimension(self.EMBEDDING_PROVIDER, self.EMBEDDING_MODEL_NAME)
        except ImportError:
            # Fallback if embeddings_factory not available
            return 3072  # Conservative default

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": False,
    }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Cached settings instance so we don't reload env repeatedly.
    """
    return Settings()


settings = get_settings()
