"""
Production RAG Pipeline Orchestrator
Integrates all components: filtering, retrieval, reranking, and generation
"""

import logging
import time
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict
import weaviate
import sys
from pathlib import Path
from models.ollama_generator import OllamaResponseGenerator

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))
from config.settings import get_settings
from models.gemini_client import GeminiClient, FilterExtractor, ResponseGenerator
from models.embedder import get_embedder
from models.reranker import get_reranker
from retrieval.retriever import HybridRetriever, RetrievalResponse
from retrieval.filter_manager import FilterManager
from data.weaviate_setup import WeaviateManager


@dataclass
class RAGResponse:
    """Complete RAG pipeline response"""
    response: str
    sources: List[Dict[str, Any]]
    active_filters: Dict[str, Any]
    filter_summary: str
    
    # Performance metrics
    total_time_ms: float
    filter_time_ms: float
    retrieval_time_ms: float
    rerank_time_ms: float
    generation_time_ms: float
    
    # System info
    total_candidates: int
    final_results: int
    cache_hits: Dict[str, bool]


class RAGPipeline:
    """
    Complete RAG Pipeline with all components integrated
    """
    
    def __init__(self):
        self.settings = get_settings()
        self.logger = logging.getLogger(__name__)
        
        # Component initialization flags
        self._weaviate_connected = False
        self._embedder_loaded = False
        self._reranker_loaded = False
        self._gemini_initialized = False
        
        # Core components (initialized lazily)
        self.weaviate_manager = None
        self.weaviate_client = None
        self.gemini_client = None
        self.embedder = None
        self.reranker = None
        self.retriever = None
        
        # Managers
        self.filter_extractor = None
        self.response_generator = None
        self.ollama_generator = None
        
        self.logger.info("RAG Pipeline orchestrator initialized")
    
    def initialize(self) -> bool:
        """Initialize all pipeline components"""
        try:
            self.logger.info("Initializing RAG Pipeline components...")
            
            # Initialize Weaviate
            if not self._initialize_weaviate():
                return False
            
            # Initialize Gemini
            if not self._initialize_gemini():
                return False
            
            # Initialize Embedder
            if not self._initialize_embedder():
                return False
            
            # Initialize Reranker
            if not self._initialize_reranker():
                return False
            
            # Initialize Retriever
            if not self._initialize_retriever():
                return False
            
            # Initialize Ollama for generation
            if not self._initialize_ollama_generator():
                self.logger.warning("Ollama generator failed, falling back to Gemini")
                # Initialize Gemini response generator as fallback
                self.response_generator = ResponseGenerator(self.gemini_client)
            
            self.logger.info("RAG Pipeline fully initialized and ready")
            return True
            
        except Exception as e:
            self.logger.error(f"Pipeline initialization failed: {e}")
            return False
    
    def query(
        self, 
        query: str, 
        conversation_history: List[Dict] = None,
        top_k: int = 40,
        use_cache: bool = True
    ) -> RAGResponse:
        """
        Main RAG pipeline query processing - UPDATED to use Ollama for generation
        
        Args:
            query: User query
            conversation_history: Previous conversation turns
            top_k: Number of final results to return
            use_cache: Whether to use caching
            
        Returns:
            Complete RAG response with generated answer and sources
        """
        start_time = time.time()
        
        if not self._check_initialization():
            return self._create_error_response(
                "Pipeline not initialized. Call initialize() first.",
                query, start_time
            )
        
        try:
            # Stage 1: Retrieval with filtering and reranking
            filter_start = time.time()
            retrieval_response = self.retriever.retrieve(
                query=query,
                conversation_history=conversation_history,
                top_k=top_k * 2,  # Get more for diversity
                use_cache=use_cache
            )
            filter_time = (time.time() - filter_start) * 1000
            
            # Stage 2: Response Generation
            generation_start = time.time()
            
            # Prepare context from retrieved results
            context_statements = []
            sources = []
            
            for i, result in enumerate(retrieval_response.results[:top_k], 1):
                context_statements.append({
                    "index": i,
                    "statement": result.statement,
                    "summary": result.summary,
                    "source": result.source,
                    "title": result.title,
                    "score": result.score
                })
                
                sources.append({
                    "statement": result.statement,
                    "summary": result.summary,
                    "source": result.source,
                    "title": result.title,
                    "url": result.url,
                    "politician": result.politician,
                    "sentiment": result.sentiment,
                    "themes": result.theme,
                    "score": result.score,
                    "citation_number": i
                })
            
            # Generate response using Ollama (CHANGED)
            conversation_context = self._build_conversation_context(conversation_history)
            if self.ollama_generator:
                # Use Ollama for generation
                generated_response = self.ollama_generator.generate_response(
                    query=query,
                    retrieved_statements=context_statements,
                    active_filters=retrieval_response.active_filters,
                    conversation_history=conversation_context
                )          
            else:
                generated_response = self.response_generator.generate_response(
                    query=query,
                    retrieved_statements=context_statements,
                    active_filters=retrieval_response.active_filters,
                    conversation_history=conversation_context
                )
            
            generation_time = (time.time() - generation_start) * 1000
            total_time = (time.time() - start_time) * 1000
            
            # Build final response
            filter_summary = self._build_filter_summary(retrieval_response.active_filters)
            
            response = RAGResponse(
                response=generated_response.get("response", "Unable to generate response"),
                sources=sources,
                active_filters=retrieval_response.active_filters,
                filter_summary=filter_summary,
                total_time_ms=total_time,
                filter_time_ms=filter_time - retrieval_response.retrieval_time_ms,
                retrieval_time_ms=retrieval_response.retrieval_time_ms,
                rerank_time_ms=retrieval_response.rerank_time_ms,
                generation_time_ms=generation_time,
                total_candidates=retrieval_response.total_candidates,
                final_results=len(sources),
                cache_hits=retrieval_response.cache_hits
            )
            
            self.logger.info(
                f"RAG query completed - Query: '{query[:50]}...' "
                f"Results: {len(sources)} Time: {total_time:.1f}ms"
            )
            
            return response
            
        except Exception as e:
            self.logger.error(f"RAG query failed: {e}")
            return self._create_error_response(str(e), query, start_time)
    
    def reset_conversation(self):
        """Reset conversation history and filters"""
        try:
            if self.retriever and hasattr(self.retriever, 'filter_manager'):
                self.retriever.filter_manager.clear_history()
            self.logger.info("Conversation reset successfully")
        except Exception as e:
            self.logger.error(f"Failed to reset conversation: {e}")
    
    def clear_caches(self):
        """Clear all system caches"""
        try:
            if self.retriever:
                self.retriever.clear_cache()
            self.logger.info("All caches cleared")
        except Exception as e:
            self.logger.error(f"Failed to clear caches: {e}")
    
    def get_status(self) -> Dict[str, Any]:
        """Get pipeline status and health information"""
        return {
            "initialized": self._check_initialization(),
            "components": {
                "weaviate": self._weaviate_connected,
                "embedder": self._embedder_loaded,
                "reranker": self._reranker_loaded,
                "gemini": self._gemini_initialized
            },
            "settings": {
                "embedding_model": self.embedder.__class__.__name__ if self.embedder else None,
                "reranker_model": self.reranker.__class__.__name__ if self.reranker else None,
                "gemini_model": self.settings.models.gemini_model
            }
        }
    
    def _initialize_weaviate(self) -> bool:
        """Initialize Weaviate connection"""
        try:
            self.weaviate_manager = WeaviateManager()
            if not self.weaviate_manager.connect():
                return False
            
            self.weaviate_client = self.weaviate_manager.client
            self._weaviate_connected = True
            self.logger.info("Weaviate initialized successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Weaviate initialization failed: {e}")
            return False
    
    def _initialize_gemini(self) -> bool:
        """Initialize Gemini client for filter extraction only"""
        try:
            self.gemini_client = GeminiClient()
            self.filter_extractor = FilterExtractor(self.gemini_client)
            # self.response_generator = ResponseGenerator(self.gemini_client)
            self._gemini_initialized = True
            self.logger.info("Gemini initialized successfully (filter extraction only)")
            return True
            
        except Exception as e:
            self.logger.error(f"Gemini initialization failed: {e}")
            return False
        
        # Initialize Ollama for response generation
    def _initialize_ollama_generator(self) -> bool:
        """Initialize Ollama generator"""
        try:
            self.ollama_generator = OllamaResponseGenerator()
            if not self.ollama_generator.initialize():
                self.ollama_generator = None  # <-- ADD THIS LINE
                return False
            
            self.logger.info("Ollama generator initialized successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Ollama generator initialization failed: {e}")
            self.ollama_generator = None  # <-- AND ADD THIS LINE
            return False
    
    def _initialize_embedder(self) -> bool:
        """Initialize query embedder"""
        try:
            self.embedder = get_embedder(prefer_sentence_transformers=True)
            if not self.embedder:
                return False
            
            self._embedder_loaded = True
            self.logger.info("Embedder initialized successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Embedder initialization failed: {e}")
            return False
    
    def _initialize_reranker(self) -> bool:
        """Initialize reranker"""
        try:
            self.reranker = get_reranker(prefer_minilm=True)
            if not self.reranker:
                self.logger.warning("Reranker initialization failed, using fallback")
                # Continue without reranker - system can work with retrieval only
                return True
            
            self._reranker_loaded = True
            self.logger.info("Reranker initialized successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Reranker initialization failed: {e}")
            # Non-critical failure - continue without reranker
            return True
    
    def _initialize_retriever(self) -> bool:
        """Initialize hybrid retriever"""
        try:
            self.retriever = HybridRetriever(
                weaviate_client=self.weaviate_client,
                gemini_client=self.gemini_client
            )
            
            # Integrate reranker if available
            if self.reranker:
                self.retriever.reranker = self.reranker
            
            self.logger.info("Retriever initialized successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Retriever initialization failed: {e}")
            return False
    
    def _check_initialization(self) -> bool:
        """Check if all critical components are initialized"""
        critical_components = [
            self._weaviate_connected,
            self._embedder_loaded,
            self._gemini_initialized
        ]
        return all(critical_components)
    
    def _build_conversation_context(self, history: List[Dict]) -> str:
        """Build conversation context string"""
        if not history:
            return ""
        
        context_parts = []
        for turn in history[-3:]:  # Last 3 turns
            if "query" in turn and "response" in turn:
                context_parts.append(f"Q: {turn['query']}")
                context_parts.append(f"A: {turn['response'][:200]}...")
        
        return "\n".join(context_parts)
    
    def _build_filter_summary(self, filters: Dict[str, Any]) -> str:
        """Build human-readable filter summary"""
        if not filters:
            return "No active filters - searching all statements"
        
        summary_parts = []
        for key, value in filters.items():
            if key == "reset":
                continue
            
            if isinstance(value, list):
                summary_parts.append(f"{key}: {', '.join(value)}")
            else:
                summary_parts.append(f"{key}: {value}")
        
        return "Active filters: " + " | ".join(summary_parts)
    
    def _create_error_response(self, error_msg: str, query: str, start_time: float) -> RAGResponse:
        """Create error response"""
        total_time = (time.time() - start_time) * 1000
        
        return RAGResponse(
            response=f"I apologize, but I encountered an error processing your query: {error_msg}",
            sources=[],
            active_filters={},
            filter_summary="No filters applied due to error",
            total_time_ms=total_time,
            filter_time_ms=0,
            retrieval_time_ms=0,
            rerank_time_ms=0,
            generation_time_ms=0,
            total_candidates=0,
            final_results=0,
            cache_hits={"result": False, "embedding": False}
        )
    
    def close(self):
        """Clean shutdown of all components"""
        try:
            if self.weaviate_manager:
                self.weaviate_manager.close()
            self.logger.info("RAG Pipeline closed successfully")
        except Exception as e:
            self.logger.error(f"Error during pipeline shutdown: {e}")


if __name__ == "__main__":
    # Test the complete RAG pipeline
    print("Testing complete RAG Pipeline...")
    
    pipeline = RAGPipeline()
    
    if pipeline.initialize():
        print("Pipeline initialized successfully!")
        
        # Test query
        test_query = "What are the politician's views on economic development?"
        print(f"\nTesting query: {test_query}")
        
        response = pipeline.query(test_query)
        
        print(f"\nResponse: {response.response[:200]}...")
        print(f"Sources: {len(response.sources)}")
        print(f"Total time: {response.total_time_ms:.1f}ms")
        print(f"Active filters: {response.active_filters}")
        
        pipeline.close()
        print("\nRAG Pipeline test completed!")
    else:
        print("Failed to initialize RAG Pipeline")







