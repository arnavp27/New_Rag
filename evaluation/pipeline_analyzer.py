"""
Advanced Pipeline Analysis and Optimization Recommendations
Analyzes evaluation results and provides specific improvement suggestions
"""

import logging
import json
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from pathlib import Path
import sys

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))
from config.settings import get_settings
from evaluation.evaluator import EvaluationResult, RAGEvaluator


@dataclass
class PipelineIssue:
    """Represents a specific pipeline issue"""
    component: str  # "retrieval", "generation", "filtering", "performance"
    severity: str  # "critical", "major", "minor"
    issue_type: str
    description: str
    evidence: Dict[str, Any]
    impact_score: float  # 0-1
    frequency: float  # How often this issue occurs (0-1)


@dataclass
class OptimizationRecommendation:
    """Represents a specific optimization recommendation"""
    component: str
    priority: str  # "high", "medium", "low"
    recommendation_type: str
    title: str
    description: str
    implementation_steps: List[str]
    expected_improvement: str
    estimated_effort: str  # "low", "medium", "high"
    affects_issues: List[str]  # Issue types this addresses


@dataclass
class PipelineAnalysisReport:
    """Complete pipeline analysis report"""
    overall_health_score: float
    component_scores: Dict[str, float]
    issues: List[PipelineIssue]
    recommendations: List[OptimizationRecommendation]
    performance_bottlenecks: List[str]
    quality_gaps: List[str]
    priority_actions: List[str]


class PipelineAnalyzer:
    """
    Advanced pipeline analyzer for identifying issues and optimization opportunities
    """
    
    def __init__(self):
        self.settings = get_settings()
        self.logger = logging.getLogger(__name__)
        
        # Thresholds for different metrics
        self.thresholds = {
            "precision_critical": 0.5,
            "precision_good": 0.8,
            "recall_critical": 0.4,
            "recall_good": 0.7,
            "faithfulness_critical": 0.6,
            "faithfulness_good": 0.85,
            "relevancy_critical": 0.5,
            "relevancy_good": 0.8,
            "diversity_critical": 0.4,
            "diversity_good": 0.7,
            "response_time_critical": 10000,  # ms
            "response_time_good": 3000,  # ms
            "hallucination_critical": 0.3,
            "hallucination_good": 0.1
        }
        
        self.logger.info("Pipeline Analyzer initialized")
    
    def analyze_evaluation_results(
        self, 
        evaluation_results: List[EvaluationResult]
    ) -> PipelineAnalysisReport:
        """
        Perform comprehensive analysis of evaluation results
        
        Args:
            evaluation_results: List of evaluation results from test runs
            
        Returns:
            Complete analysis report with issues and recommendations
        """
        self.logger.info(f"Analyzing {len(evaluation_results)} evaluation results")
        
        if not evaluation_results:
            return self._create_empty_report()
        
        # Component-wise analysis
        retrieval_issues = self._analyze_retrieval_performance(evaluation_results)
        generation_issues = self._analyze_generation_performance(evaluation_results)
        performance_issues = self._analyze_performance_metrics(evaluation_results)
        filtering_issues = self._analyze_filtering_effectiveness(evaluation_results)
        
        # Combine all issues
        all_issues = retrieval_issues + generation_issues + performance_issues + filtering_issues
        
        # Generate recommendations
        recommendations = self._generate_recommendations(all_issues, evaluation_results)
        
        # Calculate component scores
        component_scores = self._calculate_component_scores(evaluation_results)
        
        # Overall health score
        overall_health = np.mean(list(component_scores.values()))
        
        # Identify bottlenecks and gaps
        bottlenecks = self._identify_performance_bottlenecks(evaluation_results)
        quality_gaps = self._identify_quality_gaps(evaluation_results)
        priority_actions = self._prioritize_actions(recommendations)
        
        report = PipelineAnalysisReport(
            overall_health_score=overall_health,
            component_scores=component_scores,
            issues=all_issues,
            recommendations=recommendations,
            performance_bottlenecks=bottlenecks,
            quality_gaps=quality_gaps,
            priority_actions=priority_actions
        )
        
        self.logger.info(f"Analysis completed - Health score: {overall_health:.2f}")
        return report
    
    def _analyze_retrieval_performance(self, results: List[EvaluationResult]) -> List[PipelineIssue]:
        """Analyze retrieval component performance"""
        issues = []
        
        # Calculate average metrics
        precisions = [r.retrieval_metrics.precision_at_k for r in results]
        recalls = [r.retrieval_metrics.recall_at_k for r in results]
        mrrs = [r.retrieval_metrics.mrr for r in results]
        diversities = [r.retrieval_metrics.diversity_score for r in results]
        
        avg_precision = np.mean(precisions)
        avg_recall = np.mean(recalls)
        avg_mrr = np.mean(mrrs)
        avg_diversity = np.mean(diversities)
        
        # Low precision issue
        if avg_precision < self.thresholds["precision_critical"]:
            severity = "critical"
        elif avg_precision < self.thresholds["precision_good"]:
            severity = "major"
        else:
            severity = None
        
        if severity:
            issues.append(PipelineIssue(
                component="retrieval",
                severity=severity,
                issue_type="low_precision",
                description=f"Retrieval precision is {avg_precision:.2f}, below optimal threshold",
                evidence={
                    "avg_precision": avg_precision,
                    "min_precision": min(precisions),
                    "queries_affected": sum(1 for p in precisions if p < self.thresholds["precision_good"])
                },
                impact_score=1.0 - avg_precision,
                frequency=sum(1 for p in precisions if p < self.thresholds["precision_good"]) / len(precisions)
            ))
        
        # Low recall issue
        if avg_recall < self.thresholds["recall_critical"]:
            severity = "critical"
        elif avg_recall < self.thresholds["recall_good"]:
            severity = "major"
        else:
            severity = None
        
        if severity:
            issues.append(PipelineIssue(
                component="retrieval",
                severity=severity,
                issue_type="low_recall",
                description=f"Retrieval recall is {avg_recall:.2f}, missing relevant documents",
                evidence={
                    "avg_recall": avg_recall,
                    "min_recall": min(recalls),
                    "queries_affected": sum(1 for r in recalls if r < self.thresholds["recall_good"])
                },
                impact_score=1.0 - avg_recall,
                frequency=sum(1 for r in recalls if r < self.thresholds["recall_good"]) / len(recalls)
            ))
        
        # Low diversity issue
        if avg_diversity < self.thresholds["diversity_critical"]:
            severity = "major"
        elif avg_diversity < self.thresholds["diversity_good"]:
            severity = "minor"
        else:
            severity = None
        
        if severity:
            issues.append(PipelineIssue(
                component="retrieval",
                severity=severity,
                issue_type="low_diversity",
                description=f"Result diversity is {avg_diversity:.2f}, results may be repetitive",
                evidence={
                    "avg_diversity": avg_diversity,
                    "min_diversity": min(diversities),
                    "queries_affected": sum(1 for d in diversities if d < self.thresholds["diversity_good"])
                },
                impact_score=1.0 - avg_diversity,
                frequency=sum(1 for d in diversities if d < self.thresholds["diversity_good"]) / len(diversities)
            ))
        
        # Poor ranking issue (low MRR)
        if avg_mrr < 0.3:
            issues.append(PipelineIssue(
                component="retrieval",
                severity="major",
                issue_type="poor_ranking",
                description=f"Mean Reciprocal Rank is {avg_mrr:.2f}, relevant results not ranking high",
                evidence={
                    "avg_mrr": avg_mrr,
                    "queries_with_no_relevant_in_top_3": sum(1 for r in results if r.retrieval_metrics.mrr < 0.33)
                },
                impact_score=1.0 - avg_mrr,
                frequency=sum(1 for r in results if r.retrieval_metrics.mrr < 0.5) / len(results)
            ))
        
        # Insufficient results issue
        insufficient_results = [r for r in results if r.response.final_results < 3]
        if len(insufficient_results) > len(results) * 0.2:  # 20% of queries
            issues.append(PipelineIssue(
                component="retrieval",
                severity="major",
                issue_type="insufficient_results",
                description=f"{len(insufficient_results)} queries returned fewer than 3 results",
                evidence={
                    "queries_affected": len(insufficient_results),
                    "percentage": len(insufficient_results) / len(results) * 100
                },
                impact_score=len(insufficient_results) / len(results),
                frequency=len(insufficient_results) / len(results)
            ))
        
        return issues
    
    def _analyze_generation_performance(self, results: List[EvaluationResult]) -> List[PipelineIssue]:
        """Analyze generation component performance"""
        issues = []
        
        # Calculate average metrics
        faithfulness_scores = [r.generation_metrics.faithfulness for r in results]
        relevancy_scores = [r.generation_metrics.answer_relevancy for r in results]
        hallucination_scores = [r.generation_metrics.hallucination_score for r in results]
        citation_accuracies = [r.generation_metrics.citation_accuracy for r in results]
        
        avg_faithfulness = np.mean(faithfulness_scores)
        avg_relevancy = np.mean(relevancy_scores)
        avg_hallucination = np.mean(hallucination_scores)
        avg_citation = np.mean(citation_accuracies)
        
        # Low faithfulness issue
        if avg_faithfulness < self.thresholds["faithfulness_critical"]:
            severity = "critical"
        elif avg_faithfulness < self.thresholds["faithfulness_good"]:
            severity = "major"
        else:
            severity = None
        
        if severity:
            issues.append(PipelineIssue(
                component="generation",
                severity=severity,
                issue_type="low_faithfulness",
                description=f"Response faithfulness is {avg_faithfulness:.2f}, responses may not be grounded in sources",
                evidence={
                    "avg_faithfulness": avg_faithfulness,
                    "min_faithfulness": min(faithfulness_scores),
                    "queries_affected": sum(1 for f in faithfulness_scores if f < self.thresholds["faithfulness_good"])
                },
                impact_score=1.0 - avg_faithfulness,
                frequency=sum(1 for f in faithfulness_scores if f < self.thresholds["faithfulness_good"]) / len(faithfulness_scores)
            ))
        
        # High hallucination issue
        if avg_hallucination > self.thresholds["hallucination_critical"]:
            severity = "critical"
        elif avg_hallucination > self.thresholds["hallucination_good"]:
            severity = "major"
        else:
            severity = None
        
        if severity:
            issues.append(PipelineIssue(
                component="generation",
                severity=severity,
                issue_type="high_hallucination",
                description=f"Hallucination score is {avg_hallucination:.2f}, responses contain unsupported information",
                evidence={
                    "avg_hallucination": avg_hallucination,
                    "max_hallucination": max(hallucination_scores),
                    "queries_affected": sum(1 for h in hallucination_scores if h > self.thresholds["hallucination_good"])
                },
                impact_score=avg_hallucination,
                frequency=sum(1 for h in hallucination_scores if h > self.thresholds["hallucination_good"]) / len(hallucination_scores)
            ))
        
        # Low relevancy issue
        if avg_relevancy < self.thresholds["relevancy_critical"]:
            severity = "critical"
        elif avg_relevancy < self.thresholds["relevancy_good"]:
            severity = "major"
        else:
            severity = None
        
        if severity:
            issues.append(PipelineIssue(
                component="generation",
                severity=severity,
                issue_type="low_relevancy",
                description=f"Answer relevancy is {avg_relevancy:.2f}, responses don't fully address queries",
                evidence={
                    "avg_relevancy": avg_relevancy,
                    "min_relevancy": min(relevancy_scores),
                    "queries_affected": sum(1 for r in relevancy_scores if r < self.thresholds["relevancy_good"])
                },
                impact_score=1.0 - avg_relevancy,
                frequency=sum(1 for r in relevancy_scores if r < self.thresholds["relevancy_good"]) / len(relevancy_scores)
            ))
        
        # Poor citation accuracy
        if avg_citation < 0.7:
            issues.append(PipelineIssue(
                component="generation",
                severity="major",
                issue_type="poor_citations",
                description=f"Citation accuracy is {avg_citation:.2f}, references may be incorrect",
                evidence={
                    "avg_citation_accuracy": avg_citation,
                    "queries_with_poor_citations": sum(1 for c in citation_accuracies if c < 0.8)
                },
                impact_score=1.0 - avg_citation,
                frequency=sum(1 for c in citation_accuracies if c < 0.8) / len(citation_accuracies)
            ))
        
        return issues
    
    def _analyze_performance_metrics(self, results: List[EvaluationResult]) -> List[PipelineIssue]:
        """Analyze performance and efficiency metrics"""
        issues = []
        
        # Response time analysis
        response_times = [r.performance_metrics.total_time_ms for r in results]
        avg_response_time = np.mean(response_times)
        
        if avg_response_time > self.thresholds["response_time_critical"]:
            severity = "critical"
        elif avg_response_time > self.thresholds["response_time_good"]:
            severity = "major"
        else:
            severity = None
        
        if severity:
            issues.append(PipelineIssue(
                component="performance",
                severity=severity,
                issue_type="slow_response",
                description=f"Average response time is {avg_response_time:.0f}ms, exceeding acceptable limits",
                evidence={
                    "avg_response_time": avg_response_time,
                    "max_response_time": max(response_times),
                    "slow_queries": sum(1 for t in response_times if t > self.thresholds["response_time_good"])
                },
                impact_score=min(1.0, avg_response_time / self.thresholds["response_time_critical"]),
                frequency=sum(1 for t in response_times if t > self.thresholds["response_time_good"]) / len(response_times)
            ))
        
        # Cache efficiency analysis
        cache_hit_rates = [r.performance_metrics.cache_hit_rate for r in results]
        avg_cache_hit_rate = np.mean(cache_hit_rates)
        
        if avg_cache_hit_rate < 0.3:
            issues.append(PipelineIssue(
                component="performance",
                severity="minor",
                issue_type="low_cache_efficiency",
                description=f"Cache hit rate is {avg_cache_hit_rate:.2f}, caching not effective",
                evidence={
                    "avg_cache_hit_rate": avg_cache_hit_rate,
                    "queries_with_no_cache_hits": sum(1 for r in cache_hit_rates if r == 0)
                },
                impact_score=1.0 - avg_cache_hit_rate,
                frequency=1.0  # Always applies
            ))
        
        # Memory usage analysis
        memory_usages = [r.performance_metrics.memory_usage_mb for r in results if r.performance_metrics.memory_usage_mb > 0]
        if memory_usages:
            avg_memory = np.mean(memory_usages)
            if avg_memory > 2000:  # 2GB
                issues.append(PipelineIssue(
                    component="performance",
                    severity="major",
                    issue_type="high_memory_usage",
                    description=f"High memory usage: {avg_memory:.0f}MB average",
                    evidence={
                        "avg_memory_mb": avg_memory,
                        "max_memory_mb": max(memory_usages)
                    },
                    impact_score=min(1.0, avg_memory / 4000),  # Normalize by 4GB
                    frequency=1.0
                ))
        
        return issues
    
    def _analyze_filtering_effectiveness(self, results: List[EvaluationResult]) -> List[PipelineIssue]:
        """Analyze filter system effectiveness"""
        issues = []
        
        # Analyze filter application success
        queries_with_filters = [r for r in results if r.response.active_filters]
        filter_success_rate = len(queries_with_filters) / len(results)
        
        # Check for filter conflicts or misunderstandings
        filter_conflicts = []
        incorrect_filters = []
        
        for result in results:
            # Look for common filter understanding issues
            query_lower = result.query.lower()
            active_filters = result.response.active_filters
            
            # Check sentiment understanding
            if "positive" in query_lower and active_filters.get("sentiment") != "Positive":
                incorrect_filters.append(result)
            elif "negative" in query_lower and active_filters.get("sentiment") != "Negative":
                incorrect_filters.append(result)
            
            # Check theme understanding
            if "economic" in query_lower or "economy" in query_lower:
                themes = active_filters.get("theme", [])
                if isinstance(themes, list) and "Economy & Finance" not in themes:
                    incorrect_filters.append(result)
        
        # Filter understanding issues
        if len(incorrect_filters) > len(results) * 0.2:  # 20% threshold
            issues.append(PipelineIssue(
                component="filtering",
                severity="major",
                issue_type="poor_filter_understanding",
                description=f"Filter extraction failed for {len(incorrect_filters)} queries",
                evidence={
                    "failed_extractions": len(incorrect_filters),
                    "success_rate": 1.0 - (len(incorrect_filters) / len(results))
                },
                impact_score=len(incorrect_filters) / len(results),
                frequency=len(incorrect_filters) / len(results)
            ))
        
        # No filters applied when expected
        expected_filter_queries = [r for r in results if any(keyword in r.query.lower() 
                                 for keyword in ["positive", "negative", "politics", "economy", "show me", "find"])]
        no_filters_applied = [r for r in expected_filter_queries if not r.response.active_filters]
        
        if len(no_filters_applied) > len(expected_filter_queries) * 0.3:
            issues.append(PipelineIssue(
                component="filtering",
                severity="major",
                issue_type="filters_not_applied",
                description=f"Filters not applied when expected in {len(no_filters_applied)} queries",
                evidence={
                    "queries_without_expected_filters": len(no_filters_applied),
                    "expected_filter_queries": len(expected_filter_queries)
                },
                impact_score=len(no_filters_applied) / len(expected_filter_queries),
                frequency=len(no_filters_applied) / len(expected_filter_queries)
            ))
        
        return issues
    
    def _generate_recommendations(
        self, 
        issues: List[PipelineIssue], 
        results: List[EvaluationResult]
    ) -> List[OptimizationRecommendation]:
        """Generate optimization recommendations based on identified issues"""
        recommendations = []
        
        # Group issues by type
        issue_types = {}
        for issue in issues:
            issue_types.setdefault(issue.issue_type, []).append(issue)
        
        # Generate recommendations for each issue type
        for issue_type, issue_list in issue_types.items():
            severity = max(issue.severity for issue in issue_list)
            priority = "high" if severity == "critical" else "medium" if severity == "major" else "low"
            
            if issue_type == "low_precision":
                recommendations.append(OptimizationRecommendation(
                    component="retrieval",
                    priority=priority,
                    recommendation_type="algorithmic",
                    title="Improve Retrieval Precision",
                    description="Enhance query understanding and result ranking to return more relevant documents",
                    implementation_steps=[
                        "Improve query preprocessing and expansion",
                        "Tune embedding model for better semantic understanding",
                        "Enhance reranking model performance",
                        "Adjust relevance thresholds",
                        "Implement query-specific filtering"
                    ],
                    expected_improvement="15-25% increase in precision@k",
                    estimated_effort="medium",
                    affects_issues=["low_precision", "poor_ranking"]
                ))
            
            elif issue_type == "low_recall":
                recommendations.append(OptimizationRecommendation(
                    component="retrieval",
                    priority=priority,
                    recommendation_type="configuration",
                    title="Increase Retrieval Scope",
                    description="Expand search to capture more relevant documents",
                    implementation_steps=[
                        "Increase initial candidate count in retrieval",
                        "Lower similarity thresholds",
                        "Add query expansion techniques",
                        "Implement multiple retrieval strategies",
                        "Review and expand embedding coverage"
                    ],
                    expected_improvement="10-20% increase in recall@k",
                    estimated_effort="low",
                    affects_issues=["low_recall", "insufficient_results"]
                ))
            
            elif issue_type == "low_diversity":
                recommendations.append(OptimizationRecommendation(
                    component="retrieval",
                    priority=priority,
                    recommendation_type="algorithmic",
                    title="Enhance Result Diversity",
                    description="Implement diversity algorithms to reduce result redundancy",
                    implementation_steps=[
                        "Implement Maximal Marginal Relevance (MMR)",
                        "Add source-based diversity constraints",
                        "Enhance theme and sentiment diversity",
                        "Implement clustering-based deduplication",
                        "Add diversity metrics to reranking"
                    ],
                    expected_improvement="20-30% increase in diversity score",
                    estimated_effort="medium",
                    affects_issues=["low_diversity"]
                ))
            
            elif issue_type == "low_faithfulness":
                recommendations.append(OptimizationRecommendation(
                    component="generation",
                    priority=priority,
                    recommendation_type="prompt_engineering",
                    title="Improve Response Faithfulness",
                    description="Enhance source grounding and reduce hallucinations",
                    implementation_steps=[
                        "Improve generation prompts with stronger grounding instructions",
                        "Add source verification steps",
                        "Implement fact-checking mechanisms",
                        "Reduce generation temperature",
                        "Add post-processing validation"
                    ],
                    expected_improvement="15-25% increase in faithfulness",
                    estimated_effort="low",
                    affects_issues=["low_faithfulness", "high_hallucination"]
                ))
            
            elif issue_type == "slow_response":
                recommendations.append(OptimizationRecommendation(
                    component="performance",
                    priority=priority,
                    recommendation_type="optimization",
                    title="Optimize Response Time",
                    description="Reduce latency through caching and optimization",
                    implementation_steps=[
                        "Implement aggressive result caching",
                        "Optimize embedding computation",
                        "Parallelize retrieval and generation",
                        "Use smaller, faster models where appropriate",
                        "Implement progressive loading"
                    ],
                    expected_improvement="30-50% reduction in response time",
                    estimated_effort="medium",
                    affects_issues=["slow_response"]
                ))
            
            elif issue_type == "poor_filter_understanding":
                recommendations.append(OptimizationRecommendation(
                    component="filtering",
                    priority=priority,
                    recommendation_type="model_improvement",
                    title="Enhance Filter Extraction",
                    description="Improve LLM's understanding of filter intents",
                    implementation_steps=[
                        "Improve filter extraction prompts",
                        "Add more examples to prompts",
                        "Implement validation and correction",
                        "Use fine-tuned models for filter extraction",
                        "Add user feedback mechanisms"
                    ],
                    expected_improvement="20-30% improvement in filter accuracy",
                    estimated_effort="medium",
                    affects_issues=["poor_filter_understanding", "filters_not_applied"]
                ))
        
        # Additional general recommendations
        recommendations.extend(self._generate_general_recommendations(results))
        
        return recommendations
    
    def _generate_general_recommendations(self, results: List[EvaluationResult]) -> List[OptimizationRecommendation]:
        """Generate general optimization recommendations"""
        recommendations = []
        
        # Always recommend monitoring
        recommendations.append(OptimizationRecommendation(
            component="monitoring",
            priority="medium",
            recommendation_type="infrastructure",
            title="Implement Continuous Monitoring",
            description="Set up automated monitoring and alerting for pipeline health",
            implementation_steps=[
                "Add metrics collection and dashboards",
                "Set up automated evaluation runs",
                "Implement alerting for quality degradation",
                "Create performance benchmarks",
                "Add user feedback collection"
            ],
            expected_improvement="Early detection of issues",
            estimated_effort="medium",
            affects_issues=["all"]
        ))
        
        # A/B testing recommendation
        recommendations.append(OptimizationRecommendation(
            component="experimentation",
            priority="low",
            recommendation_type="infrastructure",
            title="Implement A/B Testing Framework",
            description="Enable controlled testing of different configurations",
            implementation_steps=[
                "Set up experiment framework",
                "Create baseline configurations",
                "Implement gradual rollout mechanisms",
                "Add statistical significance testing",
                "Create experiment analysis tools"
            ],
            expected_improvement="Data-driven optimization",
            estimated_effort="high",
            affects_issues=["all"]
        ))
        
        return recommendations
    
    def _calculate_component_scores(self, results: List[EvaluationResult]) -> Dict[str, float]:
        """Calculate health scores for each component"""
        retrieval_scores = [r.retrieval_score for r in results]
        generation_scores = [r.generation_score for r in results]
        
        # Performance score based on response times
        response_times = [r.performance_metrics.total_time_ms for r in results]
        avg_response_time = np.mean(response_times)
        performance_score = max(0, 1 - (avg_response_time - 1000) / 10000)  # Normalize
        
        # Filter score based on successful applications
        filter_successes = [1 if r.response.active_filters else 0 for r in results 
                           if any(keyword in r.query.lower() for keyword in ["positive", "negative", "politics", "economy"])]
        filter_score = np.mean(filter_successes) if filter_successes else 0.8
        
        return {
            "retrieval": np.mean(retrieval_scores),
            "generation": np.mean(generation_scores),
            "performance": performance_score,
            "filtering": filter_score
        }
    
    def _identify_performance_bottlenecks(self, results: List[EvaluationResult]) -> List[str]:
        """Identify performance bottlenecks"""
        bottlenecks = []
        
        # Analyze time distribution
        retrieval_times = [r.performance_metrics.retrieval_time_ms for r in results]
        generation_times = [r.performance_metrics.generation_time_ms for r in results]
        
        avg_retrieval = np.mean(retrieval_times)
        avg_generation = np.mean(generation_times)
        
        if avg_retrieval > avg_generation * 2:
            bottlenecks.append("Retrieval is the primary bottleneck")
        elif avg_generation > avg_retrieval * 2:
            bottlenecks.append("Generation is the primary bottleneck")
        
        if avg_retrieval > 3000:
            bottlenecks.append("Slow vector search or reranking")
        
        if avg_generation > 2000:
            bottlenecks.append("Slow LLM response generation")
        
        return bottlenecks
    
    def _identify_quality_gaps(self, results: List[EvaluationResult]) -> List[str]:
        """Identify quality gaps"""
        gaps = []
        
        # Analyze query categories that perform poorly
        category_performance = {}
        for result in results:
            # Extract category if available
            category = getattr(result, 'category', 'unknown')
            if category not in category_performance:
                category_performance[category] = []
            category_performance[category].append(result.overall_score)
        
        for category, scores in category_performance.items():
            if np.mean(scores) < 0.6:
                gaps.append(f"Poor performance on {category} queries")
        
        # Check for specific weaknesses
        low_faithfulness = [r for r in results if r.generation_metrics.faithfulness < 0.7]
        if len(low_faithfulness) > len(results) * 0.3:
            gaps.append("Frequent hallucinations or unfaithful responses")
        
        low_precision = [r for r in results if r.retrieval_metrics.precision_at_k < 0.6]
        if len(low_precision) > len(results) * 0.3:
            gaps.append("Consistently retrieving irrelevant documents")
        
        return gaps
    
    def _prioritize_actions(self, recommendations: List[OptimizationRecommendation]) -> List[str]:
        """Prioritize actions based on impact and effort"""
        high_impact_low_effort = [r for r in recommendations 
                                 if r.priority == "high" and r.estimated_effort == "low"]
        
        priority_actions = []
        for rec in high_impact_low_effort[:3]:  # Top 3
            priority_actions.append(f"{rec.title}: {rec.description}")
        
        # Add critical issues regardless of effort
        critical_recs = [r for r in recommendations if r.priority == "high"]
        for rec in critical_recs[:2]:
            if rec.title not in [action.split(":")[0] for action in priority_actions]:
                priority_actions.append(f"{rec.title}: {rec.description}")
        
        return priority_actions[:5]  # Top 5 actions
    
    def _create_empty_report(self) -> PipelineAnalysisReport:
        """Create empty report when no results available"""
        return PipelineAnalysisReport(
            overall_health_score=0.0,
            component_scores={},
            issues=[],
            recommendations=[],
            performance_bottlenecks=[],
            quality_gaps=[],
            priority_actions=["No evaluation results available for analysis"]
        )
    
    def save_analysis_report(self, report: PipelineAnalysisReport, filename: str = None) -> str:
        """Save analysis report to file"""
        try:
            if filename is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"pipeline_analysis_{timestamp}.json"
            
            analysis_dir = Path("analysis_reports")
            analysis_dir.mkdir(exist_ok=True)
            
            filepath = analysis_dir / filename
            
            # Convert dataclasses to dict for JSON serialization
            def convert_to_dict(obj):
                if hasattr(obj, '__dict__'):
                    return obj.__dict__
                return obj
            
            report_dict = {
                "overall_health_score": report.overall_health_score,
                "component_scores": report.component_scores,
                "issues": [convert_to_dict(issue) for issue in report.issues],
                "recommendations": [convert_to_dict(rec) for rec in report.recommendations],
                "performance_bottlenecks": report.performance_bottlenecks,
                "quality_gaps": report.quality_gaps,
                "priority_actions": report.priority_actions,
                "generated_at": datetime.now().isoformat()
            }
            
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(report_dict, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"Analysis report saved to {filepath}")
            return str(filepath)
            
        except Exception as e:
            self.logger.error(f"Failed to save analysis report: {e}")
            return ""


if __name__ == "__main__":
    # Test the pipeline analyzer
    print("Pipeline Analyzer created successfully!")
    print("Features:")
    print("- Component-wise issue analysis")
    print("- Automated recommendation generation")
    print("- Performance bottleneck identification")
    print("- Priority action planning")
    print("- Comprehensive reporting")

    