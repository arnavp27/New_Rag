"""
Evaluation module for RAG Pipeline
Provides comprehensive evaluation, testing, and analysis capabilities
"""

from .evaluator import RAGEvaluator, EvaluationResult, RetrievalMetrics, GenerationMetrics
from .test_suite import TestSuiteGenerator
from .pipeline_analyzer import PipelineAnalyzer, PipelineIssue, OptimizationRecommendation
from .run_evaluation import EvaluationRunner

__all__ = [
    "RAGEvaluator",
    "EvaluationResult", 
    "RetrievalMetrics",
    "GenerationMetrics",
    "TestSuiteGenerator",
    "PipelineAnalyzer",
    "PipelineIssue",
    "OptimizationRecommendation", 
    "EvaluationRunner"
]

__version__ = "1.0.0"
