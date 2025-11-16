"""
Production-ready configuration management for RAG Pipeline
Uses Pydantic for validation and type safety
"""

import os
from pathlib import Path
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, field_validator 
from pydantic_settings import BaseSettings 
import logging 


class PathConfig(BaseModel):
    """File path configuration with validation"""
    embeddings_path: Path = Field(
        default=Path(r"C:\db\Gemini_Generated_Json\mk_stalin\mk_stalin_embeddings.npy"),
        description="Path to pre-computed embeddings (.npy file)"
    )
    embedding_map_path: Path = Field(
        default=Path(r"C:\db\Gemini_Generated_Json\mk_stalin\mk_stalin_embedding_map.json"),
        description="Path to embedding mapping file"
    )
    source_article_path: Path = Field(
        default=Path(r"C:\db\Gemini_Generated_Json\mk_stalin\mk_stalin_consolidated_articles_excluding_none.json"),
        description="Path to source articles JSON file"
    )
    
    @field_validator("*")
    def validate_paths_exist(cls, v):
        """Ensure all paths exist"""
        if not v.exists():
            raise ValueError(f"Path does not exist: {v}")
        return v


class WeaviateConfig(BaseModel):
    """Weaviate database configuration"""
    host: str = Field(default="localhost", description="Weaviate host")
    port: int = Field(default=8080, description="Weaviate port") 
    scheme: str = Field(default="http", description="HTTP scheme")
    class_name: str = Field(default="PoliticalStatement", description="Weaviate class name")
    
    # Authentication (for production)
    api_key: Optional[str] = Field(default=None, description="Weaviate API key")
    auth_client_secret: Optional[str] = Field(default=None, description="Auth client secret")
                    
    @property
    def url(self) -> str:
        """Get full Weaviate URL"""
        return f"{self.scheme}://{self.host}:{self.port}"


class ModelConfig(BaseModel):
    """Model configuration for all ML components"""
    
    # Gemini Configuration  
    gemini_model: str = Field(default="gemini-1.5-flash", description="Gemini model name")
    gemini_temperature: float = Field(default=0.1, description="Gemini temperature for consistency")
    gemini_max_tokens: int = Field(default=2048, description="Max tokens for Gemini responses")
    
    # Ollama Configuration (NEW - for generation)
    ollama_host: str = Field(default="localhost", description="Ollama host")
    ollama_port: int = Field(default=11434, description="Ollama port")
    ollama_generation_model: str = Field(default="gemma:2b-instruct", description="Ollama model for generation")
    ollama_generation_temperature: float = Field(default=0.2, description="Temperature for generation")
    ollama_generation_max_tokens: int = Field(default=2048, description="Max tokens for generation")

    # Ollama Configuration
    ollama_embedding_model: str = Field(
        default="dengcao/qwen3-embedding-0.6b:f16", 
        description="Ollama embedding model"
    )
    
    # Reranker Configuration
    reranker_model: str = Field(
        default="Qwen/Qwen3-Reranker-0.6B", 
        description="HuggingFace reranker model"
    )
    reranker_top_k: int = Field(default=30, description="Top K results after reranking")
    
    # Retrieval Configuration
    initial_candidates: int = Field(default=50, description="Initial retrieval candidates")
    rerank_candidates: int = Field(default=40, description="Candidates to send for reranking")


class FilterSchema(BaseModel):
    """Schema for available filters - ensures type safety"""
    
    SENTIMENT_OPTIONS: List[str] = ["Positive", "Negative", "Neutral"]
    THEME_OPTIONS: List[str] = [
        "Politics", 
        "Economy & Finance", 
        "Infrastructure & Development", 
        "Health & Social Welfare", 
        "Social Justice & Reservation", 
        "Law & Governance"
    ]
    CLASSIFICATION_OPTIONS: List[str] = ["Action", "Rhetoric", "Policy"]
    TEMPORAL_FOCUS_OPTIONS: List[str] = ["Contemporaneous", "Retrospective", "Prospective"]
    CONTENT_TYPE_OPTIONS: List[str] = [
        "Factual News Reporting", 
        "Political Discourse", 
        "Policy Statement"
    ]
    PERSPECTIVE_OPTIONS: List[str] = ["By Politician", "About Politician", "Factual Reporting"]
    
    # Reset trigger phrases
    RESET_PHRASES: List[str] = [
        "start over", "reset", "clear filters", "show me everything", 
        "remove all filters", "start fresh", "new search"
    ]


class Settings(BaseSettings):
    """Main settings class with environment variable support"""
    
    # Environment
    environment: str = Field(default="development", description="Environment: development/production")
    debug: bool = Field(default=True, description="Debug mode")
    
    # API Keys
    google_api_key: str = Field(..., description="Google API key for Gemini")
    hf_token: Optional[str] = Field(default=None, description="HuggingFace token")
    
    # Component Configurations
    paths: PathConfig = Field(default_factory=PathConfig)
    weaviate: WeaviateConfig = Field(default_factory=WeaviateConfig)
    models: ModelConfig = Field(default_factory=ModelConfig)
    filters: FilterSchema = Field(default_factory=FilterSchema)
    
    # Logging Configuration
    log_level: str = Field(default="INFO", description="Logging level")
    log_format: str = Field(
        default="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        description="Log format string"
    )
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        env_nested_delimiter = "__"  # For nested configs like weaviate__host
        case_sensitive = False
        
    @field_validator("google_api_key")
    def validate_google_api_key(cls, v):
        """Ensure Google API key is provided"""
        if not v or v == "your_api_key_here":
            raise ValueError("GOOGLE_API_KEY must be set in environment or .env file")
        return v
    
    def setup_logging(self) -> None:
        """Configure logging for the application"""
        logging.basicConfig(
            level=getattr(logging, self.log_level.upper()),
            format=self.log_format,
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler("rag_pipeline.log")
            ]
        )
        
        # Set specific loggers
        logging.getLogger("weaviate").setLevel(logging.WARNING)
        logging.getLogger("httpx").setLevel(logging.WARNING)
        
    def get_filter_validation_schema(self) -> Dict[str, Any]:
        """Get filter schema for LLM prompt"""
        return {
            "sentiment": self.filters.SENTIMENT_OPTIONS,
            "theme": self.filters.THEME_OPTIONS,
            "classification": self.filters.CLASSIFICATION_OPTIONS,
            "temporal_focus": self.filters.TEMPORAL_FOCUS_OPTIONS,
            "content_type": self.filters.CONTENT_TYPE_OPTIONS,
            "perspective": self.filters.PERSPECTIVE_OPTIONS,
            "reset_phrases": self.filters.RESET_PHRASES
        }


# Global settings instance
def get_settings() -> Settings:
    """Get settings instance with caching"""
    if not hasattr(get_settings, "_instance"):
        get_settings._instance = Settings()
        get_settings._instance.setup_logging()
    return get_settings._instance


# For easy imports
settings = get_settings()


# Validation function for startup
def validate_setup() -> bool:
    """Validate entire setup before starting the application"""
    try:
        config = get_settings()
        
        # Validate paths exist
        assert config.paths.embeddings_path.exists(), "Embeddings file not found"
        assert config.paths.embedding_map_path.exists(), "Embedding map file not found"
        assert config.paths.source_article_path.exists(), "Source articles file not found"
        
        # Validate API keys
        assert config.google_api_key, "Google API key not set"
        
        logging.info("Configuration validation passed")
        return True
        
    except Exception as e:
        logging.error(f"Configuration validation failed: {e}")
        return False


if __name__ == "__main__":
    # Test configuration
    if validate_setup():
        config = get_settings()
        print("Configuration loaded successfully!")
        print(f"Environment: {config.environment}")
        print(f"Weaviate URL: {config.weaviate.url}")
        print(f"Embeddings file: {config.paths.embeddings_path}")
    else:
        print(" Configuration validation failed!")