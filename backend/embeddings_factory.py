"""
Embedding Factory - Configurable embedding model provider
Supports: Google Gemini, OpenAI, Cohere, Local (Sentence Transformers)
"""
import logging
from typing import Optional
from langchain_core.embeddings import Embeddings

logger = logging.getLogger(__name__)


class EmbeddingProvider:
    """Supported embedding providers"""
    GOOGLE = "google"
    OPENAI = "openai"
    COHERE = "cohere"
    LOCAL = "local"


def get_embeddings(
    provider: str,
    model_name: str,
    api_key: Optional[str] = None,
    dimension: Optional[int] = None,
    **kwargs
) -> Embeddings:
    """
    Factory function to get embeddings based on provider.
    
    Args:
        provider: Provider name (google, openai, cohere, local)
        model_name: Model name/identifier
        api_key: API key for the provider (not needed for local)
        dimension: Optional output dimension for models that support it
        **kwargs: Additional provider-specific arguments
    
    Returns:
        Embeddings instance configured for the specified provider
    
    Raises:
        ValueError: If provider is not supported or required dependencies are missing
    """
    provider = provider.lower().strip()
    
    logger.info(f"Initializing {provider} embeddings with model: {model_name}")
    
    # Google Gemini
    if provider == EmbeddingProvider.GOOGLE:
        try:
            from langchain_google_genai import GoogleGenerativeAIEmbeddings
        except ImportError:
            raise ValueError(
                "Google Gemini embeddings require 'langchain-google-genai'. "
                "Install with: pip install langchain-google-genai"
            )
        
        if not api_key:
            raise ValueError("GOOGLE_API_KEY is required for Google embeddings")
        
        embedding_kwargs = {
            "model": model_name,
            "google_api_key": api_key,
        }
        
        # Support dimension reduction via Matryoshka Representation Learning
        if dimension:
            embedding_kwargs["output_dimensionality"] = dimension
            logger.info(f"Using dimension reduction: {dimension}D")
        
        # Add task type if specified
        if "task_type" in kwargs:
            embedding_kwargs["task_type"] = kwargs["task_type"]
        
        return GoogleGenerativeAIEmbeddings(**embedding_kwargs)
    
    # OpenAI
    elif provider == EmbeddingProvider.OPENAI:
        try:
            from langchain_openai import OpenAIEmbeddings
        except ImportError:
            raise ValueError(
                "OpenAI embeddings require 'langchain-openai'. "
                "Install with: pip install langchain-openai"
            )
        
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required for OpenAI embeddings")
        
        embedding_kwargs = {
            "model": model_name,
            "openai_api_key": api_key,
        }
        
        # OpenAI supports dimension parameter for ada-003 models
        if dimension and "3" in model_name:
            embedding_kwargs["dimensions"] = dimension
            logger.info(f"Using custom dimensions: {dimension}D")
        
        return OpenAIEmbeddings(**embedding_kwargs)
    
    # Cohere
    elif provider == EmbeddingProvider.COHERE:
        try:
            from langchain_cohere import CohereEmbeddings
        except ImportError:
            raise ValueError(
                "Cohere embeddings require 'langchain-cohere'. "
                "Install with: pip install langchain-cohere"
            )
        
        if not api_key:
            raise ValueError("COHERE_API_KEY is required for Cohere embeddings")
        
        embedding_kwargs = {
            "model": model_name,
            "cohere_api_key": api_key,
        }
        
        # Cohere input type (search_document, search_query, classification, clustering)
        if "input_type" in kwargs:
            embedding_kwargs["input_type"] = kwargs["input_type"]
        elif "embedding_type" in kwargs:
            embedding_kwargs["input_type"] = kwargs["embedding_type"]

        
        return CohereEmbeddings(**embedding_kwargs)
    
    # Local (Sentence Transformers via HuggingFace)
    elif provider == EmbeddingProvider.LOCAL:
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
        except ImportError:
            raise ValueError(
                "Local embeddings require 'langchain-huggingface' and 'sentence-transformers'. "
                "Install with: pip install langchain-huggingface sentence-transformers"
            )
        
        embedding_kwargs = {
            "model_name": model_name,
        }
        
        # Optional: specify device (cpu, cuda, mps)
        if "device" in kwargs:
            embedding_kwargs["model_kwargs"] = {"device": kwargs["device"]}
        
        # Optional: encoding kwargs
        if "normalize_embeddings" in kwargs:
            embedding_kwargs["encode_kwargs"] = {
                "normalize_embeddings": kwargs["normalize_embeddings"]
            }
        
        logger.info(f"Loading local model: {model_name} (this may take a moment on first run)")
        return HuggingFaceEmbeddings(**embedding_kwargs)
    
    else:
        raise ValueError(
            f"Unsupported embedding provider: {provider}. "
            "Supported providers: google, openai, cohere, local"
        )


def get_embedding_dimension(provider: str, model_name: str) -> int:
    """
    Get the default dimension for a given model.
    This is helpful for automatic Pinecone index configuration.
    
    Args:
        provider: Provider name
        model_name: Model name
    
    Returns:
        Default embedding dimension
    """
    provider = provider.lower().strip()
    
    # Google Gemini models
    if provider == EmbeddingProvider.GOOGLE:
        if "embedding-001" in model_name.lower() or "gemini-embedding-001" in model_name.lower():
            return 3072  # Default for embedding-001 / gemini-embedding-001
        return 768  # Conservative default
    
    # OpenAI models
    elif provider == EmbeddingProvider.OPENAI:
        if "text-embedding-3-large" in model_name:
            return 3072
        elif "text-embedding-3-small" in model_name:
            return 1536
        elif "text-embedding-ada-002" in model_name:
            return 1536
        return 1536  # Conservative default
    
    # Cohere models
    elif provider == EmbeddingProvider.COHERE:
        if "embed-english-v3.0" in model_name or "embed-multilingual-v3.0" in model_name:
            return 1024
        return 1024  # Default
    
    # Local models - common sentence-transformers dimensions
    elif provider == EmbeddingProvider.LOCAL:
        if "all-minilm-l6-v2" in model_name.lower():
            return 384
        elif "all-mpnet-base-v2" in model_name.lower():
            return 768
        elif "bge-large" in model_name.lower():
            return 1024
        elif "bge-base" in model_name.lower():
            return 768
        elif "bge-small" in model_name.lower():
            return 384
        return 768  # Conservative default
    
    return 768  # Ultimate fallback


# Convenience function for common local models
def get_local_model_recommendations():
    """Returns a dict of recommended local models with their specs"""
    return {
        "all-MiniLM-L6-v2": {
            "full_name": "sentence-transformers/all-MiniLM-L6-v2",
            "dimension": 384,
            "speed": "Very Fast",
            "quality": "Good",
            "use_case": "General purpose, speed-critical applications"
        },
        "all-mpnet-base-v2": {
            "full_name": "sentence-transformers/all-mpnet-base-v2",
            "dimension": 768,
            "speed": "Fast",
            "quality": "Very Good",
            "use_case": "General purpose, balanced speed/quality"
        },
        "bge-base-en-v1.5": {
            "full_name": "BAAI/bge-base-en-v1.5",
            "dimension": 768,
            "speed": "Fast",
            "quality": "Excellent",
            "use_case": "English documents, high quality retrieval"
        },
        "bge-large-en-v1.5": {
            "full_name": "BAAI/bge-large-en-v1.5",
            "dimension": 1024,
            "speed": "Medium",
            "quality": "Excellent",
            "use_case": "Best local quality for English"
        },
        "bge-small-en-v1.5": {
            "full_name": "BAAI/bge-small-en-v1.5",
            "dimension": 384,
            "speed": "Very Fast",
            "quality": "Good",
            "use_case": "Lightweight, edge devices"
        }
    }
