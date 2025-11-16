"""
Main Evaluation Runner for RAG Pipeline
Orchestrates comprehensive evaluation with reporting and recommendations
"""

import logging
import argparse
import json
from typing import Dict, List, Any, Optional
from pathlib import Path
import sys
from datetime import datetime

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))
from config.settings import get_settings
from pipeline.rag_pipeline import RAGPipeline
from evaluation.evaluator import RAGEvaluator
from evaluation.test_suite import TestSuiteGenerator
from evaluation.pipeline_analyzer import PipelineAnalyzer


class EvaluationRunner:
    """
    Main evaluation orchestrator
    """
    
    def __init__(self):
        self.settings = get_settings()
        self.logger = logging.getLogger(__name__)
        
        # Initialize components
        self.pipeline = None
        self.evaluator = None
        self.test_generator = TestSuiteGenerator()
        self.analyzer = PipelineAnalyzer()
        
        self.logger.info("Evaluation Runner initialized")
    
    def run_full_evaluation(
        self,
        test_suite_path: Optional[str] = None,
        num_queries_per_category: int = 10,
        save_results: bool = True,
        generate_report: bool = True
    ) -> Dict[str, Any]:
        """
        Run complete evaluation pipeline
        
        Args:
            test_suite_path: Path to existing test suite, or None to generate new one
            num_queries_per_category: Number of queries per category if generating new suite
            save_results: Whether to save detailed results
            generate_report: Whether to generate analysis report
            
        Returns:
            Complete evaluation results and analysis
        """
        self.logger.info("Starting full RAG pipeline evaluation")
        
        try:
            # Initialize pipeline
            if not self._initialize_pipeline():
                raise RuntimeError("Failed to initialize RAG pipeline")
            
            # Load or generate test suite
            test_queries = self._prepare_test_suite(test_suite_path, num_queries_per_category)
            
            if not test_queries:
                raise RuntimeError("No test queries available")
            
            self.logger.info(f"Running evaluation with {len(test_queries)} test queries")
            
            # Run evaluation
            evaluation_results = self._run_evaluation(test_queries)
            
            # Generate analysis report
            analysis_report = None
            if generate_report and evaluation_results:
                analysis_report = self.analyzer.analyze_evaluation_results(evaluation_results)
            
            # Aggregate results
            aggregated_results = self._aggregate_evaluation_results(evaluation_results)
            
            # Save results if requested
            if save_results:
                self._save_evaluation_session(
                    test_queries, evaluation_results, aggregated_results, analysis_report
                )
            
            # Create final report
            final_report = {
                "evaluation_summary": aggregated_results,
                "analysis_report": analysis_report.__dict__ if analysis_report else None,
                "test_suite_info": {
                    "total_queries": len(test_queries),
                    "categories": self._get_category_distribution(test_queries),
                    "source": "loaded" if test_suite_path else "generated"
                },
                "pipeline_status": self.pipeline.get_status(),
                "evaluation_timestamp": datetime.now().isoformat()
            }
            
            # Print summary
            self._print_evaluation_summary(final_report)
            
            return final_report
            
        except Exception as e:
            self.logger.error(f"Full evaluation failed: {e}")
            return {"error": str(e), "status": "failed"}
        
        finally:
            # Cleanup
            if self.pipeline:
                self.pipeline.close()
    
    def run_quick_evaluation(
        self,
        custom_queries: Optional[List[str]] = None,
        use_baseline: bool = True
    ) -> Dict[str, Any]:
        """
        Run quick evaluation with baseline or custom queries
        
        Args:
            custom_queries: Custom queries to test, or None for baseline
            use_baseline: Whether to use baseline test suite
            
        Returns:
            Quick evaluation results
        """
        self.logger.info("Starting quick evaluation")
        
        try:
            # Initialize pipeline
            if not self._initialize_pipeline():
                raise RuntimeError("Failed to initialize RAG pipeline")
            
            # Prepare test queries
            if custom_queries:
                test_queries = self.test_generator.create_custom_test_cases(custom_queries)
            elif use_baseline:
                test_queries = self.test_generator.get_baseline_test_suite()
            else:
                test_queries = self.test_generator.generate_comprehensive_test_suite(
                    num_queries_per_category=3, include_edge_cases=False
                )
            
            self.logger.info(f"Running quick evaluation with {len(test_queries)} queries")
            
            # Run evaluation
            evaluation_results = self._run_evaluation(test_queries)
            
            # Quick analysis
            quick_analysis = self._quick_analysis(evaluation_results)
            
            return {
                "status": "completed",
                "test_queries": len(test_queries),
                "results": quick_analysis,
                "timestamp": datetime.now().isoformat()
            }
            
        except Exception as e:
            self.logger.error(f"Quick evaluation failed: {e}")
            return {"error": str(e), "status": "failed"}
        
        finally:
            if self.pipeline:
                self.pipeline.close()
    
    def run_single_query_evaluation(self, query: str) -> Dict[str, Any]:
        """
        Evaluate a single query with detailed analysis
        
        Args:
            query: Query to evaluate
            
        Returns:
            Detailed single query evaluation
        """
        self.logger.info(f"Evaluating single query: '{query}'")
        
        try:
            # Initialize pipeline
            if not self._initialize_pipeline():
                raise RuntimeError("Failed to initialize RAG pipeline")
            
            # Run evaluation
            result = self.evaluator.evaluate_single_query(query)
            
            return {
                "query": query,
                "evaluation_result": {
                    "overall_score": result.overall_score,
                    "retrieval_score": result.retrieval_score,
                    "generation_score": result.generation_score,
                    "response": result.response.response,
                    "sources_count": len(result.response.sources),
                    "active_filters": result.response.active_filters,
                    "performance": {
                        "total_time_ms": result.response.total_time_ms,
                        "retrieval_time_ms": result.response.retrieval_time_ms,
                        "generation_time_ms": result.response.generation_time_ms
                    },
                    "quality_metrics": {
                        "precision": result.retrieval_metrics.precision_at_k,
                        "diversity": result.retrieval_metrics.diversity_score,
                        "faithfulness": result.generation_metrics.faithfulness,
                        "relevancy": result.generation_metrics.answer_relevancy,
                        "hallucination": result.generation_metrics.hallucination_score
                    },
                    "issues": result.issues,
                    "recommendations": result.recommendations
                },
                "timestamp": datetime.now().isoformat()
            }
            
        except Exception as e:
            self.logger.error(f"Single query evaluation failed: {e}")
            return {"error": str(e), "status": "failed"}
        
        finally:
            if self.pipeline:
                self.pipeline.close()
    
    def run_comparative_evaluation(
        self,
        config_variations: List[Dict[str, Any]],
        test_queries: List[str]
    ) -> Dict[str, Any]:
        """
        Run comparative evaluation across different configurations
        
        Args:
            config_variations: List of configuration variations to test
            test_queries: Queries to test across all configurations
            
        Returns:
            Comparative evaluation results
        """
        self.logger.info(f"Running comparative evaluation with {len(config_variations)} configurations")
        
        comparative_results = {}
        
        for i, config in enumerate(config_variations):
            config_name = config.get("name", f"config_{i+1}")
            self.logger.info(f"Testing configuration: {config_name}")
            
            try:
                # Apply configuration changes
                self._apply_configuration(config)
                
                # Initialize pipeline with new config
                if not self._initialize_pipeline():
                    self.logger.error(f"Failed to initialize pipeline for {config_name}")
                    continue
                
                # Run evaluation
                test_cases = self.test_generator.create_custom_test_cases(test_queries)
                results = self._run_evaluation(test_cases)
                analysis = self._quick_analysis(results)
                
                comparative_results[config_name] = {
                    "config": config,
                    "results": analysis,
                    "status": "completed"
                }
                
                # Cleanup
                self.pipeline.close()
                
            except Exception as e:
                self.logger.error(f"Configuration {config_name} failed: {e}")
                comparative_results[config_name] = {
                    "config": config,
                    "error": str(e),
                    "status": "failed"
                }
        
        # Generate comparison report
        comparison_report = self._generate_comparison_report(comparative_results)
        
        return {
            "comparative_results": comparative_results,
            "comparison_report": comparison_report,
            "timestamp": datetime.now().isoformat()
        }
    
    def _initialize_pipeline(self) -> bool:
        """Initialize RAG pipeline and evaluator"""
        try:
            self.pipeline = RAGPipeline()
            if not self.pipeline.initialize():
                return False
            
            self.evaluator = RAGEvaluator(self.pipeline)
            return True
            
        except Exception as e:
            self.logger.error(f"Pipeline initialization failed: {e}")
            return False
    
    def _prepare_test_suite(
        self, 
        test_suite_path: Optional[str], 
        num_queries_per_category: int
    ) -> List[Dict[str, Any]]:
        """Prepare test suite from file or generate new one"""
        
        if test_suite_path and Path(test_suite_path).exists():
            self.logger.info(f"Loading test suite from: {test_suite_path}")
            return self.test_generator.load_test_suite(test_suite_path)
        else:
            self.logger.info("Generating new comprehensive test suite")
            test_queries = self.test_generator.generate_comprehensive_test_suite(
                num_queries_per_category=num_queries_per_category,
                include_edge_cases=True
            )
            
            # Save generated test suite
            saved_path = self.test_generator.save_test_suite(test_queries)
            self.logger.info(f"Generated test suite saved to: {saved_path}")
            
            return test_queries
    
    def _run_evaluation(self, test_queries: List[Dict[str, Any]]) -> List:
        """Run evaluation on test queries"""
        evaluation_results = []
        
        for i, test_case in enumerate(test_queries, 1):
            self.logger.info(f"Evaluating query {i}/{len(test_queries)}: {test_case['query'][:50]}...")
            
            try:
                result = self.evaluator.evaluate_single_query(
                    query=test_case["query"],
                    expected_themes=test_case.get("expected_themes"),
                    expected_sentiment=test_case.get("expected_sentiment"),
                    ground_truth_statements=test_case.get("ground_truth_statements")
                )
                
                # Add test case metadata to result
                result.test_category = test_case.get("category", "unknown")
                result.test_difficulty = test_case.get("difficulty", "unknown")
                
                evaluation_results.append(result)
                
            except Exception as e:
                self.logger.error(f"Failed to evaluate query {i}: {e}")
                continue
        
        return evaluation_results
    
    def _aggregate_evaluation_results(self, results: List) -> Dict[str, Any]:
        """Aggregate evaluation results into summary statistics"""
        if not results:
            return {}
        
        import numpy as np
        
        # Overall metrics
        overall_scores = [r.overall_score for r in results]
        retrieval_scores = [r.retrieval_score for r in results]
        generation_scores = [r.generation_score for r in results]
        
        # Performance metrics
        response_times = [r.response.total_time_ms for r in results]
        
        # Quality metrics
        precisions = [r.retrieval_metrics.precision_at_k for r in results]
        diversities = [r.retrieval_metrics.diversity_score for r in results]
        faithfulness = [r.generation_metrics.faithfulness for r in results]
        relevancies = [r.generation_metrics.answer_relevancy for r in results]
        
        # Category analysis
        category_performance = {}
        for result in results:
            category = getattr(result, 'test_category', 'unknown')
            if category not in category_performance:
                category_performance[category] = []
            category_performance[category].append(result.overall_score)
        
        category_averages = {
            cat: np.mean(scores) for cat, scores in category_performance.items()
        }
        
        return {
            "summary": {
                "total_queries": len(results),
                "overall_score": np.mean(overall_scores),
                "retrieval_score": np.mean(retrieval_scores),
                "generation_score": np.mean(generation_scores),
                "pass_rate": sum(1 for s in overall_scores if s >= 0.7) / len(overall_scores)
            },
            "performance": {
                "avg_response_time_ms": np.mean(response_times),
                "median_response_time_ms": np.median(response_times),
                "max_response_time_ms": np.max(response_times),
                "throughput_qps": len(results) / (sum(response_times) / 1000)
            },
            "quality_metrics": {
                "precision": {
                    "mean": np.mean(precisions),
                    "std": np.std(precisions),
                    "min": np.min(precisions),
                    "max": np.max(precisions)
                },
                "diversity": {
                    "mean": np.mean(diversities),
                    "std": np.std(diversities)
                },
                "faithfulness": {
                    "mean": np.mean(faithfulness),
                    "std": np.std(faithfulness)
                },
                "relevancy": {
                    "mean": np.mean(relevancies),
                    "std": np.std(relevancies)
                }
            },
            "category_performance": category_averages,
            "failure_analysis": {
                "low_scores": [
                    {"query": r.query, "score": r.overall_score} 
                    for r in results if r.overall_score < 0.5
                ],
                "common_issues": self._extract_common_issues(results)
            }
        }
    
    def _quick_analysis(self, results: List) -> Dict[str, Any]:
        """Quick analysis for fast evaluation"""
        if not results:
            return {"status": "no_results"}
        
        import numpy as np
        
        overall_scores = [r.overall_score for r in results]
        response_times = [r.response.total_time_ms for r in results]
        
        return {
            "overall_score": np.mean(overall_scores),
            "pass_rate": sum(1 for s in overall_scores if s >= 0.7) / len(overall_scores),
            "avg_response_time": np.mean(response_times),
            "total_queries": len(results),
            "status": "completed"
        }
    
    def _extract_common_issues(self, results: List) -> List[Dict[str, Any]]:
        """Extract most common issues across results"""
        issue_counts = {}
        
        for result in results:
            for issue in result.issues:
                issue_counts[issue] = issue_counts.get(issue, 0) + 1
        
        # Sort by frequency
        common_issues = sorted(issue_counts.items(), key=lambda x: x[1], reverse=True)
        
        return [
            {"issue": issue, "frequency": count, "percentage": count / len(results) * 100}
            for issue, count in common_issues[:5]  # Top 5
        ]
    
    def _get_category_distribution(self, test_queries: List[Dict[str, Any]]) -> Dict[str, int]:
        """Get distribution of test query categories"""
        categories = {}
        for query in test_queries:
            category = query.get("category", "unknown")
            categories[category] = categories.get(category, 0) + 1
        return categories
    
    def _save_evaluation_session(
        self,
        test_queries: List[Dict[str, Any]],
        evaluation_results: List,
        aggregated_results: Dict[str, Any],
        analysis_report
    ):
        """Save complete evaluation session"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Create session directory
            session_dir = Path("evaluation_sessions") / f"session_{timestamp}"
            session_dir.mkdir(parents=True, exist_ok=True)
            
            # Save test suite
            with open(session_dir / "test_suite.json", "w") as f:
                json.dump(test_queries, f, indent=2, default=str)
            
            # Save aggregated results
            with open(session_dir / "aggregated_results.json", "w") as f:
                json.dump(aggregated_results, f, indent=2, default=str)
            
            # Save analysis report
            if analysis_report:
                self.analyzer.save_analysis_report(analysis_report, 
                                                  session_dir / "analysis_report.json")
            
            # Save detailed results (sample)
            sample_results = evaluation_results[:10]  # Save first 10 for space
            detailed_results = []
            for result in sample_results:
                detailed_results.append({
                    "query": result.query,
                    "overall_score": result.overall_score,
                    "response": result.response.response,
                    "sources_count": len(result.response.sources),
                    "issues": result.issues,
                    "recommendations": result.recommendations
                })
            
            with open(session_dir / "sample_detailed_results.json", "w") as f:
                json.dump(detailed_results, f, indent=2, default=str)
            
            self.logger.info(f"Evaluation session saved to: {session_dir}")
            
        except Exception as e:
            self.logger.error(f"Failed to save evaluation session: {e}")
    
    def _apply_configuration(self, config: Dict[str, Any]):
        """Apply configuration changes (placeholder for future implementation)"""
        # This would modify settings based on config
        # For now, just log the configuration
        self.logger.info(f"Applying configuration: {config}")
    
    def _generate_comparison_report(self, comparative_results: Dict[str, Any]) -> Dict[str, Any]:
        """Generate comparison report across configurations"""
        completed_configs = {
            name: data for name, data in comparative_results.items() 
            if data.get("status") == "completed"
        }
        
        if not completed_configs:
            return {"error": "No configurations completed successfully"}
        
        # Find best performing configuration
        best_config = max(
            completed_configs.items(), 
            key=lambda x: x[1]["results"].get("overall_score", 0)
        )
        
        # Performance comparison
        performance_comparison = {}
        for name, data in completed_configs.items():
            results = data["results"]
            performance_comparison[name] = {
                "overall_score": results.get("overall_score", 0),
                "pass_rate": results.get("pass_rate", 0),
                "avg_response_time": results.get("avg_response_time", 0)
            }
        
        return {
            "best_configuration": {
                "name": best_config[0],
                "score": best_config[1]["results"].get("overall_score", 0)
            },
            "performance_comparison": performance_comparison,
            "total_configurations": len(comparative_results),
            "successful_configurations": len(completed_configs)
        }
    
    def _print_evaluation_summary(self, report: Dict[str, Any]):
        """Print evaluation summary to console"""
        print("\n" + "="*60)
        print("RAG PIPELINE EVALUATION SUMMARY")
        print("="*60)
        
        if "error" in report:
            print(f"❌ Evaluation failed: {report['error']}")
            return
        
        summary = report.get("evaluation_summary", {}).get("summary", {})
        
        print(f"📊 Total Queries Evaluated: {summary.get('total_queries', 0)}")
        print(f"🎯 Overall Score: {summary.get('overall_score', 0):.3f}")
        print(f"✅ Pass Rate: {summary.get('pass_rate', 0):.1%}")
        print(f"🔍 Retrieval Score: {summary.get('retrieval_score', 0):.3f}")
        print(f"💬 Generation Score: {summary.get('generation_score', 0):.3f}")
        
        # Performance metrics
        performance = report.get("evaluation_summary", {}).get("performance", {})
        print(f"⚡ Avg Response Time: {performance.get('avg_response_time_ms', 0):.1f}ms")
        
        # Analysis highlights
        analysis = report.get("analysis_report")
        if analysis:
            print(f"\n🏥 Pipeline Health Score: {analysis.get('overall_health_score', 0):.3f}")
            
            priority_actions = analysis.get("priority_actions", [])
            if priority_actions:
                print("\n🔧 Top Priority Actions:")
                for i, action in enumerate(priority_actions[:3], 1):
                    print(f"   {i}. {action}")
        
        print("="*60)


def main():
    """Main CLI interface for evaluation"""
    parser = argparse.ArgumentParser(description="RAG Pipeline Evaluation Tool")
    parser.add_argument("--mode", choices=["full", "quick", "single", "comparative"], 
                       default="quick", help="Evaluation mode")
    parser.add_argument("--query", type=str, help="Single query to evaluate (for single mode)")
    parser.add_argument("--test-suite", type=str, help="Path to test suite JSON file")
    parser.add_argument("--queries-per-category", type=int, default=5, 
                       help="Number of queries per category (for full mode)")
    parser.add_argument("--no-save", action="store_true", help="Don't save results")
    parser.add_argument("--no-report", action="store_true", help="Don't generate analysis report")
    
    args = parser.parse_args()
    
    # Set up logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    
    runner = EvaluationRunner()
    
    try:
        if args.mode == "full":
            result = runner.run_full_evaluation(
                test_suite_path=args.test_suite,
                num_queries_per_category=args.queries_per_category,
                save_results=not args.no_save,
                generate_report=not args.no_report
            )
            
        elif args.mode == "quick":
            result = runner.run_quick_evaluation(use_baseline=True)
            
        elif args.mode == "single":
            if not args.query:
                print("Error: --query required for single mode")
                return
            result = runner.run_single_query_evaluation(args.query)
            
        else:
            print(f"Mode {args.mode} not yet implemented")
            return
        
        # Print results
        if result.get("status") == "failed":
            print(f"❌ Evaluation failed: {result.get('error')}")
        else:
            print("✅ Evaluation completed successfully!")
            
    except KeyboardInterrupt:
        print("\n🛑 Evaluation interrupted by user")
    except Exception as e:
        print(f"❌ Evaluation failed with error: {e}")


if __name__ == "__main__":
    main()
