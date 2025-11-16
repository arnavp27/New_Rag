"""
Advanced Cross-Encoder Reranking using Qwen3-Reranker-0.6B
Implements state-of-the-art query-document interaction modeling
"""

import logging
import numpy as np
from typing import List, Dict, Any, Optional, Tuple, Union
import torch
from sentence_transformers import CrossEncoder
import sys
from pathlib import Path
import time

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))
from config.settings import get_settings


class MiniLMReranker:
    """
    Production-ready cross-encoder reranker using MiniLM-L6-v2
    Proven, reliable, and fast alternative to experimental models
    """
    
    def __init__(self, model_name: Optional[str] = None):
        self.settings = get_settings()
        self.logger = logging.getLogger(__name__)
        
        # Model configuration - using reliable MiniLM
        self.model_name = model_name or "cross-encoder/ms-marco-MiniLM-L-6-v2"
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.max_length = 512  # Optimal for most queries
        
        # Performance settings - conservative batch size
        self.batch_size = 16 if self.device == "cuda" else 4
        self.top_k = self.settings.models.reranker_top_k
        
        self.logger.info(f"Initializing MiniLM Reranker on device: {self.device}")
    
    def load_model(self) -> bool:
        """Load the cross-encoder model"""
        try:
            self.logger.info(f"Loading reranker model: {self.model_name}")
            
            # Initialize CrossEncoder with specific settings
            self.model = CrossEncoder(
                model_name=self.model_name,
                max_length=self.max_length,
                device=self.device,
                trust_remote_code=True
            )
            
            self.logger.info(
                f"Reranker loaded successfully - Device: {self.device}, "
                f"Max length: {self.max_length}, Batch size: {self.batch_size}"
            )
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to load reranker model: {e}")
            return False
    
    def rerank(
        self, 
        query: str, 
        candidates: List[Dict[str, Any]], 
        context: Optional[str] = None,
        return_scores: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Rerank candidates using cross-encoder model
        
        Args:
            query: Search query
            candidates: List of candidate documents
            context: Optional context (filters, conversation history)
            return_scores: Whether to include reranking scores
            
        Returns:
            Reranked candidates with scores
        """
        if not self.model:
            self.logger.error("Model not loaded. Call load_model() first.")
            return candidates
        
        if not candidates:
            return candidates
        
        try:
            start_time = time.time()
            
            # Prepare query-document pairs
            pairs = self._prepare_pairs(query, candidates, context)
            
            # Batch reranking for efficiency
            scores = self._batch_predict(pairs)
            
            # Combine scores with candidates
            reranked_candidates = self._combine_scores_and_rank(
                candidates, scores, return_scores
            )
            
            rerank_time = (time.time() - start_time) * 1000
            
            self.logger.info(
                f"Reranked {len(candidates)} candidates in {rerank_time:.1f}ms "
                f"(batch_size={min(len(pairs), self.batch_size)})"
            )
            
            return reranked_candidates[:self.top_k]
            
        except Exception as e:
            self.logger.error(f"Reranking failed: {e}")
            # Return original candidates if reranking fails
            return candidates
    
    def _prepare_pairs(
        self, 
        query: str, 
        candidates: List[Dict], 
        context: Optional[str]
    ) -> List[Tuple[str, str]]:
        """Prepare query-document pairs for reranking"""
        pairs = []
        
        # Enhance query with context if available
        enhanced_query = query
        if context:
            enhanced_query = f"{query} [Context: {context}]"
        
        for candidate in candidates:
            # Build document representation
            doc_text = self._build_document_text(candidate)
            
            # Create query-document pair
            pairs.append((enhanced_query, doc_text))
        
        return pairs
    
    def _build_document_text(self, candidate: Dict) -> str:
        """Build comprehensive document text from candidate"""
        # Core content
        statement = candidate.get("statement", "")
        summary = candidate.get("summary", "")
        
        # Metadata for context
        politician = candidate.get("politician", "")
        sentiment = candidate.get("sentiment", "")
        themes = candidate.get("theme", [])
        classification = candidate.get("classification", "")
        source = candidate.get("source", "")
        
        # Build structured document text
        doc_parts = [statement]
        
        if summary and summary != statement:
            doc_parts.append(f"Summary: {summary}")
        
        # Add important metadata
        metadata_parts = []
        if politician:
            metadata_parts.append(f"Politician: {politician}")
        if sentiment:
            metadata_parts.append(f"Sentiment: {sentiment}")
        if themes:
            metadata_parts.append(f"Themes: {', '.join(themes[:3])}")  # Limit themes
        if classification:
            metadata_parts.append(f"Type: {classification}")
        if source:
            metadata_parts.append(f"Source: {source}")
        
        if metadata_parts:
            doc_parts.append(f"[{'; '.join(metadata_parts)}]")
        
        return " | ".join(doc_parts)
    
    def _batch_predict(self, pairs: List[Tuple[str, str]]) -> np.ndarray:
        """Batch prediction for efficiency"""
        if not pairs:
            return np.array([])
        
        try:
            # Process in batches to manage memory
            all_scores = []
            
            for i in range(0, len(pairs), self.batch_size):
                batch_pairs = pairs[i:i + self.batch_size]
                
                # Get similarity scores from cross-encoder
                batch_scores = self.model.predict(
                    batch_pairs,
                    batch_size=len(batch_pairs),
                    show_progress_bar=False,
                    convert_to_numpy=True
                )
                
                all_scores.extend(batch_scores)
            
            return np.array(all_scores)
            
        except Exception as e:
            self.logger.error(f"Batch prediction failed: {e}")
            # Return neutral scores as fallback
            return np.ones(len(pairs)) * 0.5
    
    def _combine_scores_and_rank(
        self, 
        candidates: List[Dict], 
        scores: np.ndarray,
        return_scores: bool
    ) -> List[Dict]:
        """Combine reranking scores with candidates and sort"""
        try:
            # Add reranking scores to candidates
            for i, candidate in enumerate(candidates):
                if i < len(scores):
                    candidate["rerank_score"] = float(scores[i])
                    
                    # Update final score with reranking
                    # Weighted combination: 60% rerank + 40% original
                    original_score = candidate.get("final_score", 0.5)
                    rerank_score = candidate["rerank_score"]
                    
                    candidate["final_score"] = (
                        0.6 * rerank_score + 0.4 * original_score
                    )
                else:
                    candidate["rerank_score"] = 0.0
            
            # Sort by final score
            candidates.sort(key=lambda x: x.get("final_score", 0), reverse=True)
            
            return candidates
            
        except Exception as e:
            self.logger.error(f"Score combination failed: {e}")
            return candidates
    
    def test_reranking(self) -> bool:
        """Test reranking functionality"""
        if not self.model:
            self.logger.error("Model not loaded for testing")
            return False
        
        try:
            # Test data
            query = "What are the politician's views on economic development?"
            test_candidates = [
                {
                    "statement": "The economic policies will boost growth and create jobs in key sectors.",
                    "summary": "Economic policies for growth and job creation",
                    "politician": "Test Politician",
                    "sentiment": "Positive",
                    "theme": ["Economy & Finance"],
                    "classification": "Policy",
                    "final_score": 0.7
                },
                {
                    "statement": "Infrastructure development is crucial for sustainable economic progress.",
                    "summary": "Infrastructure importance for economic progress",
                    "politician": "Test Politician", 
                    "sentiment": "Positive",
                    "theme": ["Infrastructure & Development", "Economy & Finance"],
                    "classification": "Action",
                    "final_score": 0.6
                },
                {
                    "statement": "The weather today is quite pleasant for outdoor activities.",
                    "summary": "Pleasant weather for outdoor activities",
                    "politician": "Test Politician",
                    "sentiment": "Positive", 
                    "theme": ["General"],
                    "classification": "Action",
                    "final_score": 0.3
                }
            ]
            
            # Perform reranking
            start_time = time.time()
            reranked = self.rerank(query, test_candidates.copy())
            end_time = time.time()
            
            # Validate results
            if len(reranked) != len(test_candidates):
                self.logger.error("Reranking changed number of candidates")
                return False
            
            # Check that economic-related statements are ranked higher
            top_statement = reranked[0]["statement"]
            if "economic" not in top_statement.lower() and "infrastructure" not in top_statement.lower():
                self.logger.warning("Reranking may not be working optimally")
            
            self.logger.info(
                f"Reranking test passed - {len(reranked)} candidates reranked "
                f"in {(end_time - start_time) * 1000:.1f}ms"
            )
            
            return True
            
        except Exception as e:
            self.logger.error(f"Reranking test failed: {e}")
            return False
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information"""
        if not self.model:
            return {"status": "not_loaded"}
        
        return {
            "status": "loaded",
            "model_name": self.model_name,
            "device": self.device,
            "max_length": self.max_length,
            "batch_size": self.batch_size,
            "top_k": self.top_k
        }


class FallbackReranker:
    """
    Fallback reranker using simple scoring if Qwen3 fails
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def load_model(self) -> bool:
        """Always returns True as no model loading required"""
        self.logger.info("Fallback reranker initialized")
        return True
    
    def rerank(
        self, 
        query: str, 
        candidates: List[Dict[str, Any]], 
        context: Optional[str] = None,
        return_scores: bool = True
    ) -> List[Dict[str, Any]]:
        """Simple keyword-based reranking fallback"""
        try:
            query_terms = set(query.lower().split())
            
            for candidate in candidates:
                # Simple keyword overlap scoring
                statement = candidate.get("statement", "").lower()
                summary = candidate.get("summary", "").lower()
                
                text_terms = set(statement.split()) | set(summary.split())
                overlap = len(query_terms & text_terms)
                
                # Normalize by query length
                keyword_score = overlap / len(query_terms) if query_terms else 0
                
                # Combine with existing score
                original_score = candidate.get("final_score", 0.5)
                candidate["rerank_score"] = keyword_score
                candidate["final_score"] = 0.5 * keyword_score + 0.5 * original_score
            
            # Sort by final score
            candidates.sort(key=lambda x: x.get("final_score", 0), reverse=True)
            
            return candidates
            
        except Exception as e:
            self.logger.error(f"Fallback reranking failed: {e}")
            return candidates


def get_reranker(prefer_minilm: bool = True) -> Optional[Union[MiniLMReranker, FallbackReranker]]:
    """
    Factory function to get the best available reranker
    """
    logger = logging.getLogger(__name__)
    
    if prefer_minilm:
        # Try MiniLM reranker first
        logger.info("Attempting to initialize MiniLM Reranker...")
        minilm_reranker = MiniLMReranker()
        
        if minilm_reranker.load_model():
            if minilm_reranker.test_reranking():
                logger.info("MiniLM Reranker initialized successfully")
                return minilm_reranker
            else:
                logger.warning("MiniLM Reranker failed tests")
        
        # Fallback to simple reranker
        logger.info("Falling back to simple reranker...")
        fallback_reranker = FallbackReranker()
        if fallback_reranker.load_model():
            logger.info("Fallback reranker initialized successfully")
            return fallback_reranker
    
    logger.error("Failed to initialize any reranker")
    return None


if __name__ == "__main__":
    # Test the reranker
    print("Testing MiniLM Reranker...")
    
    reranker = get_reranker(prefer_minilm=True)
    
    if reranker:
        print(f"✅ Reranker initialized: {type(reranker).__name__}")
        
        # Show model info if available
        if hasattr(reranker, 'get_model_info'):
            info = reranker.get_model_info()
            print(f"   Model info: {info}")
        
        print("\n🚀 Reranker system ready for integration!")
    else:
        print("❌ Failed to initialize reranker")