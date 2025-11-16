#!/usr/bin/env python3
"""
Simple evaluation script for RAG Pipeline
Run this to quickly evaluate your pipeline performance
"""

import sys
import logging
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from evaluation.run_evaluation import EvaluationRunner


def main():
    """Run simple evaluation"""
    
    # Set up logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )
    
    print("🚀 Starting RAG Pipeline Evaluation")
    print("=" * 50)
    
    try:
        runner = EvaluationRunner()
        
        # Run quick evaluation with baseline queries
        print("Running quick evaluation with baseline test suite...")
        result = runner.run_quick_evaluation(use_baseline=True)
        
        if result.get("status") == "failed":
            print(f"❌ Evaluation failed: {result.get('error')}")
            return
        
        # Print results
        print("\n📊 EVALUATION RESULTS")
        print("=" * 30)
        print(f"Queries Tested: {result['test_queries']}")
        print(f"Overall Score: {result['results']['overall_score']:.3f}")
        print(f"Pass Rate: {result['results']['pass_rate']:.1%}")
        print(f"Avg Response Time: {result['results']['avg_response_time']:.1f}ms")
        
        # Recommendations
        if result['results']['overall_score'] < 0.7:
            print("\n⚠️  RECOMMENDATIONS:")
            print("- Overall score is below 0.7 - consider running full evaluation")
            print("- Check pipeline configuration and model performance")
            print("- Review retrieval and generation quality")
        elif result['results']['overall_score'] < 0.8:
            print("\n💡 SUGGESTIONS:")
            print("- Good performance! Consider fine-tuning for better results")
            print("- Run full evaluation to identify specific improvement areas")
        else:
            print("\n✅ EXCELLENT PERFORMANCE!")
            print("- Pipeline is performing well")
            print("- Consider running full evaluation to maintain quality")
        
        print("\n🔍 To run detailed evaluation:")
        print("python -m evaluation.run_evaluation --mode full")
        
        print("\n🎯 To evaluate a specific query:")
        print("python -m evaluation.run_evaluation --mode single --query 'Your query here'")
        
    except Exception as e:
        print(f"❌ Error during evaluation: {e}")
        print("\nPlease check:")
        print("1. RAG pipeline is properly configured")
        print("2. All dependencies are installed")
        print("3. Weaviate is running (docker-compose up)")
        print("4. Environment variables are set (.env file)")
        
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())