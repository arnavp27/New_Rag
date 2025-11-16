"""
Query embedding system using Sentence Transformers
Handles both local and HuggingFace model loading with caching
"""

import logging
import numpy as np
from typing import List, Optional, Union
import torch
from sentence_transformers import SentenceTransformer
import sys
from pathlib import Path
import os

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))
from config.settings import get_settings


class QueryEmbedder:
    """
    Production-ready query embedding using Sentence Transformers
    """
    
    def __init__(self, model_name: Optional[str] = None):
        self.settings = get_settings()
        self.logger = logging.getLogger(__name__)
        
        # Use provided model or default from config
        self.model_name = model_name or "Qwen/Qwen3-Embedding-0.6B"
        self.model = None
        self.embedding_dimension = None
        
        # Device configuration
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.logger.info(f"Using device: {self.device}")
        
    def load_model(self) -> bool:
        """Load the sentence transformer model with error handling"""
        try:
            self.logger.info(f"Loading embedding model: {self.model_name}")
            
            # Set HuggingFace token if available
            if self.settings.hf_token:
                os.environ["HUGGINGFACE_HUB_TOKEN"] = self.settings.hf_token
            
            # Load model with specific configurations
            self.model = SentenceTransformer(
                self.model_name,
                device=self.device,
                trust_remote_code=True  # Required for some models
            )
            
            # Test embedding to get dimension
            test_embedding = self.model.encode("test", convert_to_tensor=False)
            self.embedding_dimension = len(test_embedding)
            
            self.logger.info(
                f"Model loaded successfully - Dimension: {self.embedding_dimension}, "
                f"Device: {self.device}, Max sequence length: {self.model.max_seq_length}"
            )
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to load model {self.model_name}: {e}")
            return False
    
    def embed_query(self, query: str) -> Optional[np.ndarray]:
        """
        Embed a single query string
        
        Args:
            query: Query string to embed
            
        Returns:
            Embedding vector as numpy array or None if failed
        """
        if not self.model:
            self.logger.error("Model not loaded. Call load_model() first.")
            return None
        
        try:
            # Clean and validate query
            query = query.strip()
            if not query:
                self.logger.warning("Empty query provided")
                return None
            
            # Generate embedding
            embedding = self.model.encode(
                query,
                convert_to_tensor=False,
                convert_to_numpy=True,
                normalize_embeddings=True  # Normalize for cosine similarity
            )
            
            self.logger.debug(f"Generated embedding for query: '{query[:50]}...' Shape: {embedding.shape}")
            
            return embedding
            
        except Exception as e:
            self.logger.error(f"Failed to embed query '{query[:50]}...': {e}")
            return None
    
    def embed_queries(self, queries: List[str]) -> Optional[np.ndarray]:
        """
        Embed multiple queries in batch for efficiency
        
        Args:
            queries: List of query strings
            
        Returns:
            Array of embeddings or None if failed
        """
        if not self.model:
            self.logger.error("Model not loaded. Call load_model() first.")
            return None
        
        try:
            # Clean queries
            cleaned_queries = [q.strip() for q in queries if q.strip()]
            if not cleaned_queries:
                self.logger.warning("No valid queries provided")
                return None
            
            # Generate embeddings
            embeddings = self.model.encode(
                cleaned_queries,
                convert_to_tensor=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
                batch_size=32,  # Configurable batch size
                show_progress_bar=len(cleaned_queries) > 10
            )
            
            self.logger.info(f"Generated embeddings for {len(cleaned_queries)} queries")
            
            return embeddings
            
        except Exception as e:
            self.logger.error(f"Failed to embed queries: {e}")
            return None
    
    def get_embedding_dimension(self) -> Optional[int]:
        """Get the embedding dimension of the loaded model"""
        return self.embedding_dimension
    
    def test_embedding(self) -> bool:
        """Test the embedding functionality"""
        try:
            test_queries = [
                "What is the politician's view on economy?",
                "Show me positive statements about politics",
                "Infrastructure development in Tamil Nadu"
            ]
            
            # Test single embedding
            single_embedding = self.embed_query(test_queries[0])
            if single_embedding is None:
                return False
            
            # Test batch embedding
            batch_embeddings = self.embed_queries(test_queries)
            if batch_embeddings is None:
                return False
            
            # Validate dimensions
            expected_shape = (len(test_queries), self.embedding_dimension)
            if batch_embeddings.shape != expected_shape:
                self.logger.error(f"Unexpected batch embedding shape: {batch_embeddings.shape}, expected: {expected_shape}")
                return False
            
            # Test similarity (first embedding should match batch first)
            similarity = np.dot(single_embedding, batch_embeddings[0])
            if similarity < 0.99:  # Should be nearly identical
                self.logger.error(f"Single vs batch embedding mismatch: similarity={similarity}")
                return False
            
            self.logger.info("Embedding tests passed successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Embedding test failed: {e}")
            return False


class OllamaEmbedder:
    """
    Fallback Ollama-based embedder (if Sentence Transformers fails)
    """
    
    def __init__(self, model_name: Optional[str] = None):
        self.settings = get_settings()
        self.logger = logging.getLogger(__name__)
        self.model_name = model_name or self.settings.models.ollama_embedding_model
        
        # Try to import ollama
        try:
            import ollama
            self.ollama_client = ollama.Client(
                host=f"http://{self.settings.models.ollama_host}:{self.settings.models.ollama_port}"
            )
        except ImportError:
            self.logger.error("Ollama package not installed. Run: pip install ollama")
            self.ollama_client = None
    
    def load_model(self) -> bool:
        """Test Ollama connection and model availability"""
        if not self.ollama_client:
            return False
            
        try:
            # Test connection
            models = self.ollama_client.list()
            available_models = [m['name'] for m in models.get('models', [])]
            
            if self.model_name not in available_models:
                self.logger.error(f"Model {self.model_name} not found in Ollama. Available: {available_models}")
                return False
            
            self.logger.info(f"Ollama model {self.model_name} is available")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to connect to Ollama: {e}")
            return False
    
    def embed_query(self, query: str) -> Optional[np.ndarray]:
        """Embed query using Ollama"""
        if not self.ollama_client:
            return None
            
        try:
            response = self.ollama_client.embeddings(
                model=self.model_name,
                prompt=query
            )
            
            embedding = np.array(response['embedding'], dtype=np.float32)
            
            # Normalize for cosine similarity
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm
            
            return embedding
            
        except Exception as e:
            self.logger.error(f"Ollama embedding failed: {e}")
            return None


def get_embedder(prefer_sentence_transformers: bool = True) -> Optional[Union[QueryEmbedder, OllamaEmbedder]]:
    """
    Factory function to get the best available embedder
    
    Args:
        prefer_sentence_transformers: Try Sentence Transformers first
        
    Returns:
        Initialized embedder or None if both fail
    """
    logger = logging.getLogger(__name__)
    
    if prefer_sentence_transformers:
        # Try Sentence Transformers first
        logger.info("Attempting to initialize Sentence Transformers embedder...")
        st_embedder = QueryEmbedder()
        if st_embedder.load_model():
            if st_embedder.test_embedding():
                logger.info("Sentence Transformers embedder initialized successfully")
                return st_embedder
            else:
                logger.warning("Sentence Transformers embedder failed tests")
        
        # Fallback to Ollama
        logger.info("Falling back to Ollama embedder...")
        ollama_embedder = OllamaEmbedder()
        if ollama_embedder.load_model():
            logger.info("Ollama embedder initialized successfully")
            return ollama_embedder
    
    else:
        # Try Ollama first
        logger.info("Attempting to initialize Ollama embedder...")
        ollama_embedder = OllamaEmbedder()
        if ollama_embedder.load_model():
            logger.info("Ollama embedder initialized successfully")
            return ollama_embedder
        
        # Fallback to Sentence Transformers
        logger.info("Falling back to Sentence Transformers embedder...")
        st_embedder = QueryEmbedder()
        if st_embedder.load_model():
            if st_embedder.test_embedding():
                logger.info("Sentence Transformers embedder initialized successfully")
                return st_embedder
    
    logger.error("Failed to initialize any embedder")
    return None


if __name__ == "__main__":
    # Test both embedders
    import time
    
    print("Testing Sentence Transformers Embedder...")
    st_embedder = QueryEmbedder()
    
    if st_embedder.load_model():
        if st_embedder.test_embedding():
            # Performance test
            test_query = "What are the politician's views on economic development?"
            
            start_time = time.time()
            embedding = st_embedder.embed_query(test_query)
            end_time = time.time()
            
            if embedding is not None:
                print(f"✅ Sentence Transformers working!")
                print(f"   Embedding dimension: {len(embedding)}")
                print(f"   Inference time: {end_time - start_time:.3f}s")
                print(f"   Sample values: {embedding[:5]}")
            else:
                print("❌ Failed to generate embedding")
        else:
            print("❌ Embedding tests failed")
    else:
        print("❌ Failed to load Sentence Transformers model")
    
    print("\nTesting factory function...")
    embedder = get_embedder(prefer_sentence_transformers=True)
    if embedder:
        print(f"✅ Factory returned: {type(embedder).__name__}")
        test_embedding = embedder.embed_query("Test query")
        if test_embedding is not None:
            print(f"   Embedding shape: {test_embedding.shape}")
        else:
            print("❌ Factory embedder failed to generate embedding")
    else:
        print("❌ Factory failed to return any embedder")
