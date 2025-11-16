"""
Comprehensive RAG Pipeline Evaluation System
Evaluates retrieval quality, response generation, and overall pipeline performance
"""

import logging
import json
import time
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
import sys

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))
from config.settings import get_settings
from pipeline.rag_pipeline import RAGPipeline, RAGResponse
from models.gemini_client import GeminiClient
from data.loader import DataLoader


@dataclass
class RetrievalMetrics:
    """Metrics for retrieval evaluation"""
    precision_at_k: float
    recall_at_k: float
    mrr: float  # Mean Reciprocal Rank
    map_score: float  # Mean Average Precision
    diversity_score: float
    relevance_scores: List[float]
    total_candidates: int
    final_results: int


@dataclass
class GenerationMetrics:
    """Metrics for response generation evaluation"""
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float
    response_length: int
    citation_accuracy: float
    hallucination_score: float


@dataclass
class PerformanceMetrics:
    """Performance and efficiency metrics"""
    total_time_ms: float
    retrieval_time_ms: float
    generation_time_ms: float
    cache_hit_rate: float
    memory_usage_mb: float
    throughput_qps: float


@dataclass
class EvaluationResult:
    """Complete evaluation result"""
    query: str
    query_id: str
    timestamp: datetime
    
    # Pipeline response
    response: RAGResponse
    
    # Evaluation metrics
    retrieval_metrics: RetrievalMetrics
    generation_metrics: GenerationMetrics
    performance_metrics: PerformanceMetrics
    
    # Issues detected
    issues: List[str]
    recommendations: List[str]
    
    # Overall scores
    overall_score: float
    retrieval_score: float
    generation_score: float


class RAGEvaluator:
    """
    Comprehensive RAG Pipeline Evaluator
    """
    
    def __init__(self, pipeline: RAGPipeline):
        self.settings = get_settings()
        self.logger = logging.getLogger(__name__)
        self.pipeline = pipeline
        
        # Initialize Gemini for evaluation
        self.gemini_client = GeminiClient()
        
        # Load ground truth data if available
        self.data_loader = DataLoader()
        
        # Evaluation criteria
        self.relevance_threshold = 0.7
        self.diversity_threshold = 0.6
        self.faithfulness_threshold = 0.8
        
        self.logger.info("RAG Evaluator initialized")
    
    def evaluate_single_query(
        self, 
        query: str, 
        expected_themes: Optional[List[str]] = None,
        expected_sentiment: Optional[str] = None,
        ground_truth_statements: Optional[List[str]] = None
    ) -> EvaluationResult:
        """
        Evaluate a single query comprehensively
        
        Args:
            query: Query to evaluate
            expected_themes: Expected themes in results (for evaluation)
            expected_sentiment: Expected sentiment filter
            ground_truth_statements: Known relevant statements for this query
            
        Returns:
            Complete evaluation result
        """
        query_id = f"eval_{int(time.time() * 1000)}"
        start_time = time.time()
        
        try:
            self.logger.info(f"Evaluating query: '{query}'")
            
            # Get pipeline response
            response = self.pipeline.query(query)
            
            # Evaluate retrieval
            retrieval_metrics = self._evaluate_retrieval(
                query, response, ground_truth_statements, expected_themes, expected_sentiment
            )
            
            # Evaluate generation
            generation_metrics = self._evaluate_generation(
                query, response
            )
            
            # Evaluate performance
            performance_metrics = self._evaluate_performance(
                response, start_time
            )
            
            # Detect issues and generate recommendations
            issues, recommendations = self._analyze_issues(
                response, retrieval_metrics, generation_metrics
            )
            
            # Calculate overall scores
            retrieval_score = self._calculate_retrieval_score(retrieval_metrics)
            generation_score = self._calculate_generation_score(generation_metrics)
            overall_score = (retrieval_score + generation_score) / 2
            
            # Create evaluation result
            result = EvaluationResult(
                query=query,
                query_id=query_id,
                timestamp=datetime.now(),
                response=response,
                retrieval_metrics=retrieval_metrics,
                generation_metrics=generation_metrics,
                performance_metrics=performance_metrics,
                issues=issues,
                recommendations=recommendations,
                overall_score=overall_score,
                retrieval_score=retrieval_score,
                generation_score=generation_score
            )
            
            self.logger.info(
                f"Evaluation completed - Overall: {overall_score:.2f}, "
                f"Retrieval: {retrieval_score:.2f}, Generation: {generation_score:.2f}"
            )
            
            return result
            
        except Exception as e:
            self.logger.error(f"Evaluation failed for query '{query}': {e}")
            # Return minimal result
            return self._create_error_result(query, query_id, str(e))
    
    def evaluate_test_set(
        self, 
        test_queries: List[Dict[str, Any]],
        save_results: bool = True
    ) -> Dict[str, Any]:
        """
        Evaluate a set of test queries
        
        Args:
            test_queries: List of test query dictionaries with 'query' and optional metadata
            save_results: Whether to save detailed results
            
        Returns:
            Aggregated evaluation results
        """
        self.logger.info(f"Evaluating test set with {len(test_queries)} queries")
        
        results = []
        start_time = time.time()
        
        for i, test_case in enumerate(test_queries, 1):
            self.logger.info(f"Evaluating query {i}/{len(test_queries)}")
            
            query = test_case["query"]
            expected_themes = test_case.get("expected_themes")
            expected_sentiment = test_case.get("expected_sentiment")
            ground_truth = test_case.get("ground_truth_statements")
            
            result = self.evaluate_single_query(
                query, expected_themes, expected_sentiment, ground_truth
            )
            results.append(result)
        
        # Aggregate results
        aggregated = self._aggregate_results(results)
        
        total_time = time.time() - start_time
        aggregated["evaluation_time_seconds"] = total_time
        aggregated["queries_evaluated"] = len(test_queries)
        
        # Save results if requested
        if save_results:
            self._save_evaluation_results(results, aggregated)
        
        self.logger.info(f"Test set evaluation completed in {total_time:.2f}s")
        return aggregated
    
    def _evaluate_retrieval(
        self, 
        query: str, 
        response: RAGResponse,
        ground_truth: Optional[List[str]],
        expected_themes: Optional[List[str]],
        expected_sentiment: Optional[str]
    ) -> RetrievalMetrics:
        """Evaluate retrieval quality"""
        try:
            results = response.sources
            
            # Calculate relevance scores using Gemini
            relevance_scores = self._calculate_relevance_scores(query, results)
            
            # Precision and Recall at K
            if ground_truth:
                precision_k, recall_k = self._calculate_precision_recall_at_k(
                    results, ground_truth, k=len(results)
                )
            else:
                # Use relevance threshold as proxy
                relevant_count = sum(1 for score in relevance_scores if score >= self.relevance_threshold)
                precision_k = relevant_count / len(results) if results else 0
                recall_k = 0.8  # Assume good recall if no ground truth
            
            # Mean Reciprocal Rank
            mrr = self._calculate_mrr(relevance_scores)
            
            # Mean Average Precision
            map_score = self._calculate_map(relevance_scores)
            
            # Diversity Score
            diversity_score = self._calculate_diversity_score(results)
            
            return RetrievalMetrics(
                precision_at_k=precision_k,
                recall_at_k=recall_k,
                mrr=mrr,
                map_score=map_score,
                diversity_score=diversity_score,
                relevance_scores=relevance_scores,
                total_candidates=response.total_candidates,
                final_results=response.final_results
            )
            
        except Exception as e:
            self.logger.error(f"Retrieval evaluation failed: {e}")
            return RetrievalMetrics(0, 0, 0, 0, 0, [], 0, 0)
    
    def _evaluate_generation(self, query: str, response: RAGResponse) -> GenerationMetrics:
        """Evaluate response generation quality"""
        try:
            # Use Gemini to evaluate generation quality
            evaluation_prompt = self._build_generation_evaluation_prompt(
                query, response.response, response.sources
            )
            
            gemini_response = self.gemini_client.generate_content(
                evaluation_prompt,
                custom_config={"temperature": 0.1, "max_output_tokens": 1024}
            )
            
            if gemini_response:
                scores = self.gemini_client.extract_json_from_response(gemini_response)
            else:
                scores = {}
            
            # Extract scores with defaults
            faithfulness = scores.get("faithfulness", 0.5)
            answer_relevancy = scores.get("answer_relevancy", 0.5)
            context_precision = scores.get("context_precision", 0.5)
            context_recall = scores.get("context_recall", 0.5)
            
            # Calculate citation accuracy
            citation_accuracy = self._calculate_citation_accuracy(
                response.response, response.sources
            )
            
            # Calculate hallucination score
            hallucination_score = self._calculate_hallucination_score(
                response.response, response.sources
            )
            
            return GenerationMetrics(
                faithfulness=faithfulness,
                answer_relevancy=answer_relevancy,
                context_precision=context_precision,
                context_recall=context_recall,
                response_length=len(response.response),
                citation_accuracy=citation_accuracy,
                hallucination_score=hallucination_score
            )
            
        except Exception as e:
            self.logger.error(f"Generation evaluation failed: {e}")
            return GenerationMetrics(0.5, 0.5, 0.5, 0.5, 0, 0, 1.0)
    
    def _evaluate_performance(self, response: RAGResponse, start_time: float) -> PerformanceMetrics:
        """Evaluate performance metrics"""
        try:
            import psutil
            import os
            
            # Memory usage
            process = psutil.Process(os.getpid())
            memory_usage = process.memory_info().rss / 1024 / 1024  # MB
            
            # Cache hit rate
            cache_hits = sum(response.cache_hits.values())
            total_cache_checks = len(response.cache_hits)
            cache_hit_rate = cache_hits / total_cache_checks if total_cache_checks > 0 else 0
            
            # Throughput (simplified)
            total_time_seconds = response.total_time_ms / 1000
            throughput = 1 / total_time_seconds if total_time_seconds > 0 else 0
            
            return PerformanceMetrics(
                total_time_ms=response.total_time_ms,
                retrieval_time_ms=response.retrieval_time_ms,
                generation_time_ms=response.generation_time_ms,
                cache_hit_rate=cache_hit_rate,
                memory_usage_mb=memory_usage,
                throughput_qps=throughput
            )
            
        except Exception as e:
            self.logger.error(f"Performance evaluation failed: {e}")
            return PerformanceMetrics(0, 0, 0, 0, 0, 0)
    
    def _calculate_relevance_scores(self, query: str, results: List[Dict]) -> List[float]:
        """Calculate relevance scores for retrieved results"""
        if not results:
            return []
        
        try:
            # Use Gemini to score relevance
            relevance_prompt = f"""
            Rate the relevance of each statement to the query on a scale of 0.0 to 1.0.
            
            Query: "{query}"
            
            Statements:
            {chr(10).join([f"{i+1}. {result['statement'][:200]}..." for i, result in enumerate(results)])}
            
            Return a JSON array of scores: [0.8, 0.6, 0.9, ...]
            """
            
            response = self.gemini_client.generate_content(
                relevance_prompt,
                custom_config={"temperature": 0.1}
            )
            
            if response:
                scores_data = self.gemini_client.extract_json_from_response(response)
                if isinstance(scores_data, list):
                    return [float(score) for score in scores_data[:len(results)]]
            
            # Fallback: use simple keyword matching
            query_terms = set(query.lower().split())
            scores = []
            
            for result in results:
                statement = result.get("statement", "").lower()
                statement_terms = set(statement.split())
                overlap = len(query_terms & statement_terms)
                score = min(1.0, overlap / len(query_terms)) if query_terms else 0.5
                scores.append(score)
            
            return scores
            
        except Exception as e:
            self.logger.error(f"Relevance scoring failed: {e}")
            return [0.5] * len(results)
    
    def _calculate_precision_recall_at_k(
        self, 
        results: List[Dict], 
        ground_truth: List[str], 
        k: int
    ) -> Tuple[float, float]:
        """Calculate precision and recall at K"""
        try:
            if not results or not ground_truth:
                return 0.0, 0.0
            
            # Get top K results
            top_k_statements = [result["statement"] for result in results[:k]]
            
            # Calculate overlap with ground truth
            relevant_retrieved = 0
            for statement in top_k_statements:
                for gt_statement in ground_truth:
                    # Simple similarity check (could be enhanced)
                    if self._are_statements_similar(statement, gt_statement):
                        relevant_retrieved += 1
                        break
            
            precision = relevant_retrieved / k if k > 0 else 0
            recall = relevant_retrieved / len(ground_truth) if ground_truth else 0
            
            return precision, recall
            
        except Exception as e:
            self.logger.error(f"Precision/Recall calculation failed: {e}")
            return 0.0, 0.0
    
    def _calculate_mrr(self, relevance_scores: List[float]) -> float:
        """Calculate Mean Reciprocal Rank"""
        for i, score in enumerate(relevance_scores, 1):
            if score >= self.relevance_threshold:
                return 1.0 / i
        return 0.0
    
    def _calculate_map(self, relevance_scores: List[float]) -> float:
        """Calculate Mean Average Precision"""
        if not relevance_scores:
            return 0.0
        
        relevant_count = 0
        cumulative_precision = 0.0
        
        for i, score in enumerate(relevance_scores, 1):
            if score >= self.relevance_threshold:
                relevant_count += 1
                precision_at_i = relevant_count / i
                cumulative_precision += precision_at_i
        
        return cumulative_precision / relevant_count if relevant_count > 0 else 0.0
    
    def _calculate_diversity_score(self, results: List[Dict]) -> float:
        """Calculate diversity score based on sources and themes"""
        if not results:
            return 0.0
        
        try:
            # Source diversity
            sources = [result.get("source", "unknown") for result in results]
            unique_sources = len(set(sources))
            source_diversity = unique_sources / len(sources)
            
            # Theme diversity
            all_themes = []
            for result in results:
                themes = result.get("themes", [])
                if isinstance(themes, list):
                    all_themes.extend(themes)
            
            unique_themes = len(set(all_themes))
            theme_diversity = min(1.0, unique_themes / 5)  # Normalize by expected theme count
            
            # Sentiment diversity
            sentiments = [result.get("sentiment", "Neutral") for result in results]
            unique_sentiments = len(set(sentiments))
            sentiment_diversity = unique_sentiments / 3  # Positive, Negative, Neutral
            
            # Weighted average
            diversity_score = (
                source_diversity * 0.4 + 
                theme_diversity * 0.4 + 
                sentiment_diversity * 0.2
            )
            
            return min(1.0, diversity_score)
            
        except Exception as e:
            self.logger.error(f"Diversity calculation failed: {e}")
            return 0.5
    
    def _build_generation_evaluation_prompt(
        self, 
        query: str, 
        response: str, 
        sources: List[Dict]
    ) -> str:
        """Build prompt for generation evaluation"""
        
        source_texts = []
        for i, source in enumerate(sources[:5], 1):
            source_texts.append(f"[{i}] {source.get('statement', '')}")
        
        return f"""
        Evaluate the quality of this RAG system response on multiple dimensions:

        ## QUERY: "{query}"

        ## RESPONSE: "{response}"

        ## SOURCE CONTEXT:
        {chr(10).join(source_texts)}

        ## EVALUATION CRITERIA:

        1. **Faithfulness** (0.0-1.0): How well does the response stay true to the source context? 
           - 1.0 = Fully grounded in sources, no hallucinations
           - 0.0 = Contains false information not in sources

        2. **Answer Relevancy** (0.0-1.0): How well does the response address the query?
           - 1.0 = Directly and completely answers the question
           - 0.0 = Completely irrelevant to the query

        3. **Context Precision** (0.0-1.0): How relevant are the sources to the query?
           - 1.0 = All sources are highly relevant
           - 0.0 = Sources are irrelevant

        4. **Context Recall** (0.0-1.0): How well do the sources cover the query topic?
           - 1.0 = Sources provide comprehensive coverage
           - 0.0 = Sources miss important aspects

        Return only a JSON object with scores:
        {{
            "faithfulness": 0.8,
            "answer_relevancy": 0.9,
            "context_precision": 0.7,
            "context_recall": 0.6
        }}
        """
    
    def _calculate_citation_accuracy(self, response: str, sources: List[Dict]) -> float:
        """Calculate how accurately citations are used"""
        try:
            import re
            
            # Find citation patterns [1], [2], etc.
            citations = re.findall(r'\[(\d+)\]', response)
            
            if not citations:
                return 0.5  # No citations used
            
            valid_citations = 0
            for citation in citations:
                try:
                    cite_num = int(citation)
                    if 1 <= cite_num <= len(sources):
                        valid_citations += 1
                except ValueError:
                    continue
            
            return valid_citations / len(citations) if citations else 0.5
            
        except Exception as e:
            self.logger.error(f"Citation accuracy calculation failed: {e}")
            return 0.5
    
    def _calculate_hallucination_score(self, response: str, sources: List[Dict]) -> float:
        """Calculate hallucination score (lower is better)"""
        try:
            # Simple approach: check if response contains information not in sources
            source_texts = " ".join([source.get("statement", "") for source in sources])
            
            # Use Gemini for hallucination detection
            hallucination_prompt = f"""
            Check if the response contains information not supported by the sources.
            Rate hallucination on scale 0.0-1.0 where:
            - 0.0 = No hallucinations, fully grounded
            - 1.0 = Significant hallucinations, false information
            
            Response: "{response}"
            
            Sources: "{source_texts[:1000]}..."
            
            Return only a number between 0.0 and 1.0:
            """
            
            gemini_response = self.gemini_client.generate_content(
                hallucination_prompt,
                custom_config={"temperature": 0.1}
            )
            
            if gemini_response:
                try:
                    score = float(gemini_response.strip())
                    return max(0.0, min(1.0, score))
                except ValueError:
                    pass
            
            # Fallback: simple keyword check
            response_words = set(response.lower().split())
            source_words = set(source_texts.lower().split())
            
            if not response_words:
                return 0.5
            
            overlap = len(response_words & source_words)
            coverage = overlap / len(response_words)
            hallucination_score = 1.0 - coverage
            
            return max(0.0, min(1.0, hallucination_score))
            
        except Exception as e:
            self.logger.error(f"Hallucination scoring failed: {e}")
            return 0.5
    
    def _are_statements_similar(self, stmt1: str, stmt2: str, threshold: float = 0.8) -> bool:
        """Check if two statements are similar"""
        try:
            # Simple Jaccard similarity
            words1 = set(stmt1.lower().split())
            words2 = set(stmt2.lower().split())
            
            if not words1 or not words2:
                return False
            
            intersection = len(words1 & words2)
            union = len(words1 | words2)
            
            similarity = intersection / union if union > 0 else 0
            return similarity >= threshold
            
        except Exception:
            return False
    
    def _analyze_issues(
        self, 
        response: RAGResponse, 
        retrieval_metrics: RetrievalMetrics,
        generation_metrics: GenerationMetrics
    ) -> Tuple[List[str], List[str]]:
        """Analyze issues and generate recommendations"""
        issues = []
        recommendations = []
        
        # Retrieval issues
        if retrieval_metrics.precision_at_k < 0.6:
            issues.append("Low retrieval precision")
            recommendations.append("Improve query understanding or add more selective filters")
        
        if retrieval_metrics.diversity_score < self.diversity_threshold:
            issues.append("Low result diversity")
            recommendations.append("Enhance diversity algorithms or adjust source sampling")
        
        if len(response.sources) < 3:
            issues.append("Insufficient sources retrieved")
            recommendations.append("Lower retrieval thresholds or expand search scope")
        
        # Generation issues
        if generation_metrics.faithfulness < self.faithfulness_threshold:
            issues.append("Low faithfulness - potential hallucinations")
            recommendations.append("Improve source grounding or adjust generation prompts")
        
        if generation_metrics.answer_relevancy < 0.7:
            issues.append("Answer not fully relevant to query")
            recommendations.append("Enhance query analysis or improve response templates")
        
        if generation_metrics.citation_accuracy < 0.8:
            issues.append("Poor citation accuracy")
            recommendations.append("Fix citation generation logic")
        
        # Performance issues
        if response.total_time_ms > 5000:
            issues.append("Slow response time")
            recommendations.append("Optimize retrieval or enable more aggressive caching")
        
        return issues, recommendations
    
    def _calculate_retrieval_score(self, metrics: RetrievalMetrics) -> float:
        """Calculate overall retrieval score"""
        weights = {
            "precision": 0.3,
            "recall": 0.2,
            "mrr": 0.2,
            "map": 0.2,
            "diversity": 0.1
        }
        
        score = (
            metrics.precision_at_k * weights["precision"] +
            metrics.recall_at_k * weights["recall"] +
            metrics.mrr * weights["mrr"] +
            metrics.map_score * weights["map"] +
            metrics.diversity_score * weights["diversity"]
        )
        
        return min(1.0, max(0.0, score))
    
    def _calculate_generation_score(self, metrics: GenerationMetrics) -> float:
        """Calculate overall generation score"""
        weights = {
            "faithfulness": 0.3,
            "relevancy": 0.3,
            "context_precision": 0.2,
            "context_recall": 0.2
        }
        
        score = (
            metrics.faithfulness * weights["faithfulness"] +
            metrics.answer_relevancy * weights["relevancy"] +
            metrics.context_precision * weights["context_precision"] +
            metrics.context_recall * weights["context_recall"]
        )
        
        # Penalty for hallucinations
        score = score * (1 - metrics.hallucination_score * 0.5)
        
        return min(1.0, max(0.0, score))
    
    def _aggregate_results(self, results: List[EvaluationResult]) -> Dict[str, Any]:
        """Aggregate multiple evaluation results"""
        if not results:
            return {}
        
        # Calculate averages
        total_results = len(results)
        
        # Retrieval metrics
        avg_precision = np.mean([r.retrieval_metrics.precision_at_k for r in results])
        avg_recall = np.mean([r.retrieval_metrics.recall_at_k for r in results])
        avg_mrr = np.mean([r.retrieval_metrics.mrr for r in results])
        avg_diversity = np.mean([r.retrieval_metrics.diversity_score for r in results])
        
        # Generation metrics
        avg_faithfulness = np.mean([r.generation_metrics.faithfulness for r in results])
        avg_relevancy = np.mean([r.generation_metrics.answer_relevancy for r in results])
        avg_hallucination = np.mean([r.generation_metrics.hallucination_score for r in results])
        
        # Performance metrics
        avg_total_time = np.mean([r.performance_metrics.total_time_ms for r in results])
        avg_cache_hit_rate = np.mean([r.performance_metrics.cache_hit_rate for r in results])
        
        # Overall scores
        avg_overall = np.mean([r.overall_score for r in results])
        avg_retrieval_score = np.mean([r.retrieval_score for r in results])
        avg_generation_score = np.mean([r.generation_score for r in results])
        
        # Issue analysis
        all_issues = []
        all_recommendations = []
        for result in results:
            all_issues.extend(result.issues)
            all_recommendations.extend(result.recommendations)
        
        # Count most common issues
        issue_counts = {}
        for issue in all_issues:
            issue_counts[issue] = issue_counts.get(issue, 0) + 1
        
        common_issues = sorted(issue_counts.items(), key=lambda x: x[1], reverse=True)
        
        return {
            "summary": {
                "total_queries": total_results,
                "overall_score": round(avg_overall, 3),
                "retrieval_score": round(avg_retrieval_score, 3),
                "generation_score": round(avg_generation_score, 3)
            },
            "retrieval_metrics": {
                "precision_at_k": round(avg_precision, 3),
                "recall_at_k": round(avg_recall, 3),
                "mrr": round(avg_mrr, 3),
                "diversity_score": round(avg_diversity, 3)
            },
            "generation_metrics": {
                "faithfulness": round(avg_faithfulness, 3),
                "answer_relevancy": round(avg_relevancy, 3),
                "hallucination_score": round(avg_hallucination, 3)
            },
            "performance_metrics": {
                "avg_response_time_ms": round(avg_total_time, 1),
                "cache_hit_rate": round(avg_cache_hit_rate, 3)
            },
            "common_issues": common_issues[:5],  # Top 5 issues
            "pass_rate": {
                "retrieval_passing": sum(1 for r in results if r.retrieval_score >= 0.7) / total_results,
                "generation_passing": sum(1 for r in results if r.generation_score >= 0.7) / total_results,
                "overall_passing": sum(1 for r in results if r.overall_score >= 0.7) / total_results
            }
        }
    
    def _save_evaluation_results(
        self, 
        results: List[EvaluationResult], 
        aggregated: Dict[str, Any]
    ):
        """Save evaluation results to files"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Create evaluation directory
            eval_dir = Path("evaluation_results")
            eval_dir.mkdir(exist_ok=True)
            
            # Save aggregated results
            with open(eval_dir / f"aggregated_{timestamp}.json", "w") as f:
                json.dump(aggregated, f, indent=2, default=str)
            
            # Save detailed results
            detailed_results = [asdict(result) for result in results]
            with open(eval_dir / f"detailed_{timestamp}.json", "w") as f:
                json.dump(detailed_results, f, indent=2, default=str)
            
            self.logger.info(f"Evaluation results saved to {eval_dir}")
            
        except Exception as e:
            self.logger.error(f"Failed to save evaluation results: {e}")
    
    def _create_error_result(self, query: str, query_id: str, error: str) -> EvaluationResult:
        """Create error evaluation result"""
        from pipeline.rag_pipeline import RAGResponse
        
        # Create minimal error response
        error_response = RAGResponse(
            response=f"Error: {error}",
            sources=[],
            active_filters={},
            filter_summary="Error occurred",
            total_time_ms=0,
            filter_time_ms=0,
            retrieval_time_ms=0,
            rerank_time_ms=0,
            generation_time_ms=0,
            total_candidates=0,
            final_results=0,
            cache_hits={"result": False, "embedding": False}
        )
        
        return EvaluationResult(
            query=query,
            query_id=query_id,
            timestamp=datetime.now(),
            response=error_response,
            retrieval_metrics=RetrievalMetrics(0, 0, 0, 0, 0, [], 0, 0),
            generation_metrics=GenerationMetrics(0, 0, 0, 0, 0, 0, 1.0),
            performance_metrics=PerformanceMetrics(0, 0, 0, 0, 0, 0),
            issues=[f"Evaluation error: {error}"],
            recommendations=["Fix the underlying issue before re-evaluating"],
            overall_score=0.0,
            retrieval_score=0.0,
            generation_score=0.0
        )