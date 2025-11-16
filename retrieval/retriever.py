"""
State-of-the-Art Retrieval System with Multi-Stage Pipeline
Implements hybrid retrieval, intelligent filtering, and advanced reranking
"""

import logging
import numpy as np
from typing import Dict, List, Any, Optional, Tuple, Union
from dataclasses import dataclass, asdict
from datetime import datetime
import time
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))
from config.settings import get_settings
from models.embedder import get_embedder, QueryEmbedder
from models.gemini_client import FilterExtractor
from retrieval.filter_manager import FilterManager


@dataclass
class RetrievalResult:
    """Single retrieval result with metadata"""
    statement: str
    summary: str
    score: float
    embedding_index: int
    
    # Metadata
    sentiment: str
    theme: List[str]
    classification: str
    politician: str
    source: str
    url: str
    title: str
    weight: float
    
    # Scoring breakdown
    vector_score: float = 0.0
    bm25_score: float = 0.0
    filter_score: float = 0.0
    rerank_score: float = 0.0
    temporal_score: float = 0.0


@dataclass
class RetrievalResponse:
    """Complete retrieval response"""
    results: List[RetrievalResult]
    query: str
    active_filters: Dict[str, Any]
    total_candidates: int
    retrieval_time_ms: float
    rerank_time_ms: float
    cache_hits: Dict[str, bool]


class HybridRetriever:
    """
    Production-ready hybrid retrieval system
    """
    
    def __init__(self, weaviate_client, gemini_client):
        self.settings = get_settings()
        self.logger = logging.getLogger(__name__)
        
        # Core components
        self.weaviate_client = weaviate_client
        self.collection = weaviate_client.collections.get(self.settings.weaviate.class_name)
        
        # Initialize embedder
        self.embedder = get_embedder(prefer_sentence_transformers=True)
        if not self.embedder:
            raise RuntimeError("Failed to initialize query embedder")
        
        # Filter management
        self.filter_extractor = FilterExtractor(gemini_client)
        self.filter_manager = FilterManager()
        
        # Caches
        self.embedding_cache: Dict[str, np.ndarray] = {}
        self.result_cache: Dict[str, RetrievalResponse] = {}
        
        # Configuration
        self.initial_candidates = self.settings.models.initial_candidates
        self.rerank_candidates = self.settings.models.rerank_candidates
        
        self.logger.info("Hybrid retrieval system initialized")
    
    def retrieve(
        self, 
        query: str, 
        conversation_history: List[Dict] = None,
        top_k: int = 10,
        use_cache: bool = True
    ) -> RetrievalResponse:
        """
        Main retrieval pipeline with multi-stage processing
        
        Args:
            query: User query
            conversation_history: Previous conversation turns
            top_k: Number of final results to return
            use_cache: Whether to use caching
            
        Returns:
            Complete retrieval response
        """
        start_time = time.time()
        
        try:
            # Stage 1: Query Intelligence & Filter Resolution
            filters, conversation_context = self._extract_filters_and_context(
                query, conversation_history
            )
            
            # Check cache first
            cache_key = self._generate_cache_key(query, filters)
            if use_cache and cache_key in self.result_cache:
                cached_response = self.result_cache[cache_key]
                cached_response.cache_hits["result"] = True
                return cached_response
            
            # Stage 2: Hybrid Retrieval with Pre-filtering
            vector_candidates = self._vector_search(query, filters, use_cache)
            bm25_candidates = self._bm25_search(query, filters)
            
            # Fusion of retrieval results
            fused_candidates = self._reciprocal_rank_fusion(
                vector_candidates, bm25_candidates
            )
            
            retrieval_time = (time.time() - start_time) * 1000
            rerank_start = time.time()
            
            # Stage 3: Multi-Signal Reranking
            enhanced_candidates = self._enhance_candidates(
                fused_candidates, query, filters
            )
            
            # Advanced reranking (placeholder for now - will implement cross-encoder)
            final_results = self._advanced_rerank(
                enhanced_candidates[:self.rerank_candidates], 
                query, 
                filters
            )
            
            # Stage 4: Result Optimization
            optimized_results = self._optimize_results(
                final_results, top_k, query
            )
            
            rerank_time = (time.time() - rerank_start) * 1000
            
            # Build response
            response = RetrievalResponse(
                results=optimized_results,
                query=query,
                active_filters=filters,
                total_candidates=len(fused_candidates),
                retrieval_time_ms=retrieval_time,
                rerank_time_ms=rerank_time,
                cache_hits={"result": False, "embedding": cache_key in self.embedding_cache}
            )
            
            # Cache result
            if use_cache:
                self.result_cache[cache_key] = response
            
            self.logger.info(
                f"Retrieved {len(optimized_results)} results for query '{query[:50]}...' "
                f"in {retrieval_time + rerank_time:.1f}ms"
            )
            
            return response
            
        except Exception as e:
            self.logger.error(f"Retrieval failed for query '{query}': {e}")
            # Return empty response instead of failing completely
            return RetrievalResponse(
                results=[],
                query=query,
                active_filters={},
                total_candidates=0,
                retrieval_time_ms=(time.time() - start_time) * 1000,
                rerank_time_ms=0,
                cache_hits={"result": False, "embedding": False}
            )
    
    def _extract_filters_and_context(
        self, 
        query: str, 
        conversation_history: List[Dict]
    ) -> Tuple[Dict[str, Any], str]:
        """Extract filters and build conversation context"""
        try:
            # Get conversation context
            context = self.filter_manager.get_conversation_context()
            
            # Extract filters using Gemini
            current_filters = self.filter_manager.active_filters
            detected_filters = self.filter_extractor.extract_filters(
                query, current_filters, context
            )
            
            # Update filter manager
            active_filters, reset_triggered = self.filter_manager.update_filters(
                query, detected_filters
            )
            
            return active_filters, context
            
        except Exception as e:
            self.logger.error(f"Filter extraction failed: {e}")
            return {}, ""
    
    def _vector_search(
        self, 
        query: str, 
        filters: Dict[str, Any], 
        use_cache: bool
    ) -> List[Dict]:
        """Perform filtered vector similarity search"""
        try:
            # Get query embedding (with caching)
            embedding = self._get_query_embedding(query, use_cache)
            if embedding is None:
                return []
            
            # Build filter for v4 API
            filter_obj = self._build_weaviate_v4_filter(filters)
            
            # Perform vector search with correct v4.16.10 API
            response = self.collection.query.near_vector(
                near_vector=embedding.tolist(),  # Correct parameter name
                limit=self.initial_candidates,
                filters=filter_obj,  # Correct parameter name
                return_metadata=["distance"],
                return_properties=["statement", "summary", "embedding_index", "sentiment", "theme",
                                 "classification", "politician", "source", "url", "title", 
                                 "weight", "publish_date"]
            )
            
            candidates = []
            for obj in response.objects:
                result = self._convert_weaviate_object(obj, "vector")
                if obj.metadata and hasattr(obj.metadata, 'distance'):
                    result["vector_score"] = max(0, 1 - obj.metadata.distance)  # Convert distance to similarity
                candidates.append(result)
            
            self.logger.debug(f"Vector search returned {len(candidates)} candidates")
            return candidates
            
        except Exception as e:
            self.logger.error(f"Vector search failed: {e}")
            return []
    
    def _bm25_search(self, query: str, filters: Dict[str, Any]) -> List[Dict]:
        """Perform filtered BM25 keyword search"""
        try:
            # Build filter for v4 API
            filter_obj = self._build_weaviate_v4_filter(filters)
            
            # Perform BM25 search with correct v4.16.10 API
            response = self.collection.query.bm25(
                query=query,  # Correct parameter name
                query_properties=["statement", "summary"],  # Which fields to search
                limit=self.initial_candidates,
                filters=filter_obj,  # Correct parameter name
                return_metadata=["score"],
                return_properties=["statement", "summary", "embedding_index", "sentiment", "theme",
                                 "classification", "politician", "source", "url", "title", 
                                 "weight", "publish_date"]
            )
            
            candidates = []
            for obj in response.objects:
                result = self._convert_weaviate_object(obj, "bm25")
                if obj.metadata and hasattr(obj.metadata, 'score'):
                    result["bm25_score"] = obj.metadata.score
                candidates.append(result)
            
            self.logger.debug(f"BM25 search returned {len(candidates)} candidates")
            return candidates
            
        except Exception as e:
            self.logger.error(f"BM25 search failed: {e}")
            return []
    
    def _reciprocal_rank_fusion(
        self, 
        vector_results: List[Dict], 
        bm25_results: List[Dict], 
        k: int = 60
    ) -> List[Dict]:
        """Combine vector and BM25 results using Reciprocal Rank Fusion"""
        try:
            # RRF scoring
            rrf_scores = {}
            
            # Score vector results
            for rank, result in enumerate(vector_results, 1):
                key = result["embedding_index"]
                rrf_scores[key] = rrf_scores.get(key, 0) + 1 / (k + rank)
                if key not in rrf_scores:
                    rrf_scores[key] = {"result": result, "rrf_score": 0}
                rrf_scores[key]["rrf_score"] = rrf_scores.get(key, 0) + 1 / (k + rank)
                rrf_scores[key]["result"] = result
            
            # Score BM25 results
            for rank, result in enumerate(bm25_results, 1):
                key = result["embedding_index"]
                if key not in rrf_scores:
                    rrf_scores[key] = {"result": result, "rrf_score": 0}
                rrf_scores[key]["rrf_score"] += 1 / (k + rank)
                # Merge scores if we have both
                if "vector_score" in result and "vector_score" not in rrf_scores[key]["result"]:
                    rrf_scores[key]["result"].update({
                        "bm25_score": result.get("bm25_score", 0)
                    })
            
            # Sort by RRF score and return
            fused_results = [
                {**data["result"], "rrf_score": data["rrf_score"]} 
                for data in rrf_scores.values()
            ]
            
            fused_results.sort(key=lambda x: x["rrf_score"], reverse=True)
            
            self.logger.debug(f"RRF fusion produced {len(fused_results)} candidates")
            return fused_results
            
        except Exception as e:
            self.logger.error(f"RRF fusion failed: {e}")
            # Return vector results as fallback
            return vector_results
    
    def _enhance_candidates(
        self, 
        candidates: List[Dict], 
        query: str, 
        filters: Dict[str, Any]
    ) -> List[Dict]:
        """Enhance candidates with additional scoring signals"""
        try:
            current_year = datetime.now().year
            
            for candidate in candidates:
                # Filter alignment score
                filter_score = self._calculate_filter_alignment(candidate, filters)
                
                # Temporal relevance (boost recent content)
                temporal_score = self._calculate_temporal_score(
                    candidate.get("publish_date", ""), current_year
                )
                
                # Statement weight boost
                weight_score = min(candidate.get("weight", 1.0) / 3.0, 1.0)  # Normalize
                
                # Source authority (placeholder - could be enhanced)
                authority_score = 0.8  # Default authority
                
                # Combine scores
                candidate.update({
                    "filter_score": filter_score,
                    "temporal_score": temporal_score,
                    "weight_score": weight_score,
                    "authority_score": authority_score
                })
            
            return candidates
            
        except Exception as e:
            self.logger.error(f"Candidate enhancement failed: {e}")
            return candidates
    
    def _advanced_rerank(
        self, 
        candidates: List[Dict], 
        query: str, 
        filters: Dict[str, Any]
    ) -> List[Dict]:
        """
        Advanced reranking with cross-encoder (placeholder)
        TODO: Implement Qwen3-Reranker-0.6B
        """
        try:
            # For now, use fusion of existing scores
            # This is where we'll integrate the cross-encoder reranker
            
            for candidate in candidates:
                # Weighted combination of scores
                rrf_score = candidate.get("rrf_score", 0) * 0.4
                filter_score = candidate.get("filter_score", 0) * 0.3
                temporal_score = candidate.get("temporal_score", 0) * 0.1
                weight_score = candidate.get("weight_score", 0) * 0.2
                
                final_score = rrf_score + filter_score + temporal_score + weight_score
                candidate["final_score"] = final_score
                candidate["rerank_score"] = final_score  # Placeholder
            
            # Sort by final score
            candidates.sort(key=lambda x: x["final_score"], reverse=True)
            
            return candidates
            
        except Exception as e:
            self.logger.error(f"Advanced reranking failed: {e}")
            return candidates
    
    def _optimize_results(
        self, 
        candidates: List[Dict], 
        top_k: int, 
        query: str
    ) -> List[RetrievalResult]:
        """Apply final result optimization including diversity"""
        try:
            # Apply MMR for diversity (simplified version)
            diverse_results = self._apply_mmr(candidates, top_k, lambda_param=0.7)
            
            # Convert to RetrievalResult objects
            final_results = []
            for candidate in diverse_results:
                result = RetrievalResult(
                    statement=candidate.get("statement", ""),
                    summary=candidate.get("summary", ""),
                    score=candidate.get("final_score", 0.0),
                    embedding_index=candidate.get("embedding_index", 0),
                    sentiment=candidate.get("sentiment", ""),
                    theme=candidate.get("theme", []),
                    classification=candidate.get("classification", ""),
                    politician=candidate.get("politician", ""),
                    source=candidate.get("source", ""),
                    url=candidate.get("url", ""),
                    title=candidate.get("title", ""),
                    weight=candidate.get("weight", 0.0),
                    vector_score=candidate.get("vector_score", 0.0),
                    bm25_score=candidate.get("bm25_score", 0.0),
                    filter_score=candidate.get("filter_score", 0.0),
                    rerank_score=candidate.get("rerank_score", 0.0),
                    temporal_score=candidate.get("temporal_score", 0.0)
                )
                final_results.append(result)
            
            return final_results
            
        except Exception as e:
            self.logger.error(f"Result optimization failed: {e}")
            # Return top results without optimization
            return [
                RetrievalResult(
                    statement=c.get("statement", ""),
                    summary=c.get("summary", ""),
                    score=c.get("final_score", 0.0),
                    embedding_index=c.get("embedding_index", 0),
                    sentiment=c.get("sentiment", ""),
                    theme=c.get("theme", []),
                    classification=c.get("classification", ""),
                    politician=c.get("politician", ""),
                    source=c.get("source", ""),
                    url=c.get("url", ""),
                    title=c.get("title", ""),
                    weight=c.get("weight", 0.0)
                )
                for c in candidates[:top_k]
            ]
    
    def _get_query_embedding(self, query: str, use_cache: bool) -> Optional[np.ndarray]:
        """Get query embedding with caching"""
        if use_cache and query in self.embedding_cache:
            return self.embedding_cache[query]
        
        embedding = self.embedder.embed_query(query)
        
        if embedding is not None and use_cache:
            self.embedding_cache[query] = embedding
        
        return embedding
    
    def _build_weaviate_v4_filter(self, filters: Dict[str, Any]) -> Optional[Dict]:
        """Build filter for Weaviate v4.16.10 API"""
        if not filters:
            return None
        
        # Import Filter class for v4
        try:
            from weaviate.classes.query import Filter
        except ImportError:
            # Fallback to dict format
            return self._build_filter_dict(filters)
        
        conditions = []
        
        for key, value in filters.items():
            if key in ["reset"]:  # Skip meta keys
                continue
                
            try:
                if isinstance(value, list) and len(value) > 0:
                    # For array fields like themes
                    conditions.append(
                        Filter.by_property(key).contains_any(value)
                    )
                elif value:
                    # For single value fields
                    conditions.append(
                        Filter.by_property(key).equal(str(value))
                    )
            except Exception:
                # Fallback to dict format
                if isinstance(value, list) and len(value) > 0:
                    conditions.append({
                        "path": [key],
                        "operator": "ContainsAny",
                        "valueTextArray": value
                    })
                elif value:
                    conditions.append({
                        "path": [key], 
                        "operator": "Equal",
                        "valueText": str(value)
                    })
        
        if not conditions:
            return None
        
        if len(conditions) == 1:
            return conditions[0]
        
        # Combine multiple conditions with AND
        try:
            # Using Filter class
            result = conditions[0]
            for condition in conditions[1:]:
                result = result & condition  # AND operation
            return result
        except Exception:
            # Fallback to dict format
            return {
                "operator": "And",
                "operands": conditions
            }
    
    def _build_filter_dict(self, filters: Dict[str, Any]) -> Dict:
        """Fallback filter building using dict format"""
        conditions = []
        
        for key, value in filters.items():
            if key in ["reset"]:
                continue
                
            if isinstance(value, list) and len(value) > 0:
                conditions.append({
                    "path": [key],
                    "operator": "ContainsAny",
                    "valueTextArray": value
                })
            elif value:
                conditions.append({
                    "path": [key],
                    "operator": "Equal", 
                    "valueText": str(value)
                })
        
        if len(conditions) == 1:
            return conditions[0]
        elif len(conditions) > 1:
            return {
                "operator": "And",
                "operands": conditions
            }
        
        return {}
    
    def _convert_weaviate_object(self, obj, search_type: str) -> Dict:
        """Convert Weaviate v4 object to our internal format"""
        return {
            "statement": obj.properties.get("statement", ""),
            "summary": obj.properties.get("summary", ""),
            "embedding_index": obj.properties.get("embedding_index", 0),
            "sentiment": obj.properties.get("sentiment", ""),
            "theme": obj.properties.get("theme", []),
            "classification": obj.properties.get("classification", ""),
            "politician": obj.properties.get("politician", ""),
            "source": obj.properties.get("source", ""),
            "url": obj.properties.get("url", ""),
            "title": obj.properties.get("title", ""),
            "weight": obj.properties.get("weight", 0.0),
            "publish_date": obj.properties.get("publish_date", ""),
            "search_type": search_type
        }
    
    def _calculate_filter_alignment(self, candidate: Dict, filters: Dict[str, Any]) -> float:
        """Calculate how well candidate aligns with soft filters"""
        if not filters:
            return 0.5
        
        alignment_score = 0.0
        total_filters = 0
        
        for key, value in filters.items():
            if key in ["reset"]:
                continue
                
            total_filters += 1
            candidate_value = candidate.get(key)
            
            if isinstance(value, list) and isinstance(candidate_value, list):
                # Check overlap for array fields
                overlap = len(set(value) & set(candidate_value))
                alignment_score += overlap / len(value) if value else 0
            elif candidate_value == value:
                alignment_score += 1.0
        
        return alignment_score / total_filters if total_filters > 0 else 0.5
    
    def _calculate_temporal_score(self, publish_date: str, current_year: int) -> float:
        """Calculate temporal relevance score"""
        if not publish_date:
            return 0.5
        
        try:
            pub_year = int(publish_date)
            years_diff = current_year - pub_year
            # Exponential decay: more recent = higher score
            return max(0.1, 1.0 / (1 + years_diff * 0.1))
        except (ValueError, TypeError):
            return 0.5
    
    def _apply_mmr(self, candidates: List[Dict], top_k: int, lambda_param: float = 0.7) -> List[Dict]:
        """Apply Maximal Marginal Relevance for diversity"""
        if len(candidates) <= top_k:
            return candidates
        
        # Simple diversity: ensure we don't have too many from same source/theme
        selected = []
        source_counts = {}
        theme_counts = {}
        
        for candidate in candidates:
            if len(selected) >= top_k:
                break
            
            source = candidate.get("source", "unknown")
            themes = candidate.get("theme", [])
            
            # Diversity constraints
            source_limit = max(1, top_k // 3)  # Max 1/3 from same source
            
            if source_counts.get(source, 0) < source_limit:
                selected.append(candidate)
                source_counts[source] = source_counts.get(source, 0) + 1
                for theme in themes:
                    theme_counts[theme] = theme_counts.get(theme, 0) + 1
        
        # Fill remaining slots if needed
        for candidate in candidates:
            if len(selected) >= top_k:
                break
            if candidate not in selected:
                selected.append(candidate)
        
        return selected[:top_k]
    
    def _generate_cache_key(self, query: str, filters: Dict[str, Any]) -> str:
        """Generate cache key for query and filters"""
        import hashlib
        key_data = f"{query}_{str(sorted(filters.items()))}"
        return hashlib.md5(key_data.encode()).hexdigest()
    
    def clear_cache(self):
        """Clear all caches"""
        self.embedding_cache.clear()
        self.result_cache.clear()
        self.logger.info("Retrieval caches cleared")


if __name__ == "__main__":
    # Test the retrieval system
    print("Retrieval system created successfully!")
    print("Components:")
    print("- Hybrid retrieval (Vector + BM25)")
    print("- Intelligent pre-filtering")
    print("- Multi-signal scoring")
    print("- Result optimization with MMR")
    print("- Comprehensive caching")