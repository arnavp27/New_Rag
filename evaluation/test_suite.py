"""
Test Suite Generator and Management for RAG Pipeline
Creates diverse test cases and manages evaluation datasets
"""

import logging
import json
import random
from typing import Dict, List, Any, Optional
from pathlib import Path
from datetime import datetime
import sys

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))
from config.settings import get_settings
from data.loader import DataLoader


class TestSuiteGenerator:
    """
    Generate comprehensive test suites for RAG evaluation
    """
    
    def __init__(self):
        self.settings = get_settings()
        self.logger = logging.getLogger(__name__)
        self.data_loader = DataLoader()
        
        # Load data for test generation
        try:
            self.embeddings, self.embedding_map, self.articles, self.statements_index = self.data_loader.load_all_data()
        except Exception as e:
            self.logger.error(f"Failed to load data for test generation: {e}")
            self.statements_index = {}
        
        self.logger.info("Test Suite Generator initialized")
    
    def generate_comprehensive_test_suite(
        self, 
        num_queries_per_category: int = 10,
        include_edge_cases: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Generate a comprehensive test suite covering different query types
        
        Args:
            num_queries_per_category: Number of queries per category
            include_edge_cases: Whether to include edge case queries
            
        Returns:
            List of test query dictionaries
        """
        self.logger.info(f"Generating comprehensive test suite with {num_queries_per_category} queries per category")
        
        test_queries = []
        
        # Category 1: Simple factual queries
        test_queries.extend(self._generate_factual_queries(num_queries_per_category))
        
        # Category 2: Filter-based queries
        test_queries.extend(self._generate_filter_queries(num_queries_per_category))
        
        # Category 3: Complex analytical queries
        test_queries.extend(self._generate_analytical_queries(num_queries_per_category))
        
        # Category 4: Temporal queries
        test_queries.extend(self._generate_temporal_queries(num_queries_per_category))
        
        # Category 5: Conversational queries
        test_queries.extend(self._generate_conversational_queries(num_queries_per_category))
        
        if include_edge_cases:
            # Category 6: Edge cases
            test_queries.extend(self._generate_edge_cases(num_queries_per_category // 2))
        
        # Shuffle to randomize order
        random.shuffle(test_queries)
        
        self.logger.info(f"Generated {len(test_queries)} test queries")
        return test_queries
    
    def _generate_factual_queries(self, count: int) -> List[Dict[str, Any]]:
        """Generate simple factual queries"""
        queries = [
            {
                "query": "What is MK Stalin's position on economic development?",
                "category": "factual",
                "expected_themes": ["Economy & Finance"],
                "difficulty": "easy"
            },
            {
                "query": "Show me statements about infrastructure projects",
                "category": "factual",
                "expected_themes": ["Infrastructure & Development"],
                "difficulty": "easy"
            },
            {
                "query": "What did the politician say about social welfare?",
                "category": "factual",
                "expected_themes": ["Health & Social Welfare"],
                "difficulty": "easy"
            },
            {
                "query": "Find statements about Tamil Nadu politics",
                "category": "factual",
                "expected_themes": ["Politics"],
                "difficulty": "easy"
            },
            {
                "query": "What are the politician's views on governance?",
                "category": "factual",
                "expected_themes": ["Law & Governance"],
                "difficulty": "easy"
            },
            {
                "query": "Show me statements about Ariyalur district",
                "category": "factual",
                "expected_location": "Ariyalur",
                "difficulty": "medium"
            },
            {
                "query": "What projects were launched in 2024?",
                "category": "factual",
                "expected_temporal": "recent",
                "difficulty": "medium"
            },
            {
                "query": "Find statements from Times of India",
                "category": "factual",
                "expected_source": "timesofindia.indiatimes",
                "difficulty": "easy"
            },
            {
                "query": "What did the politician say about AIADMK?",
                "category": "factual",
                "expected_themes": ["Politics"],
                "expected_entities": ["AIADMK"],
                "difficulty": "medium"
            },
            {
                "query": "Show me statements about industrial development",
                "category": "factual",
                "expected_themes": ["Economy & Finance", "Infrastructure & Development"],
                "difficulty": "medium"
            }
        ]
        
        return queries[:count]
    
    def _generate_filter_queries(self, count: int) -> List[Dict[str, Any]]:
        """Generate queries that test filtering capabilities"""
        queries = [
            {
                "query": "Show me positive statements about politics",
                "category": "filter",
                "expected_filters": {"sentiment": "Positive", "theme": ["Politics"]},
                "difficulty": "easy"
            },
            {
                "query": "Find negative statements about the economy",
                "category": "filter",
                "expected_filters": {"sentiment": "Negative", "theme": ["Economy & Finance"]},
                "difficulty": "easy"
            },
            {
                "query": "What rhetorical statements has the politician made?",
                "category": "filter",
                "expected_filters": {"classification": "Rhetoric", "perspective": "By Politician"},
                "difficulty": "medium"
            },
            {
                "query": "Show me policy statements about social welfare",
                "category": "filter",
                "expected_filters": {"classification": "Policy", "theme": ["Health & Social Welfare"]},
                "difficulty": "medium"
            },
            {
                "query": "Find statements about the politician rather than by them",
                "category": "filter",
                "expected_filters": {"perspective": "About Politician"},
                "difficulty": "medium"
            },
            {
                "query": "Show me contemporary political statements",
                "category": "filter",
                "expected_filters": {"temporal_focus": "Contemporaneous", "theme": ["Politics"]},
                "difficulty": "medium"
            },
            {
                "query": "Find retrospective statements about governance",
                "category": "filter",
                "expected_filters": {"temporal_focus": "Retrospective", "theme": ["Law & Governance"]},
                "difficulty": "medium"
            },
            {
                "query": "What factual news reports mention infrastructure?",
                "category": "filter",
                "expected_filters": {"content_type": "Factual News Reporting", "theme": ["Infrastructure & Development"]},
                "difficulty": "hard"
            },
            {
                "query": "Show me political discourse with negative sentiment",
                "category": "filter",
                "expected_filters": {"content_type": "Political Discourse", "sentiment": "Negative"},
                "difficulty": "hard"
            },
            {
                "query": "Find neutral statements about multiple themes",
                "category": "filter",
                "expected_filters": {"sentiment": "Neutral"},
                "difficulty": "medium"
            }
        ]
        
        return queries[:count]
    
    def _generate_analytical_queries(self, count: int) -> List[Dict[str, Any]]:
        """Generate complex analytical queries"""
        queries = [
            {
                "query": "How has the politician's stance on economic policy evolved over time?",
                "category": "analytical",
                "expected_themes": ["Economy & Finance"],
                "complexity": "high",
                "difficulty": "hard"
            },
            {
                "query": "Compare the politician's rhetoric vs policy statements on infrastructure",
                "category": "analytical",
                "expected_themes": ["Infrastructure & Development"],
                "expected_classifications": ["Rhetoric", "Policy"],
                "complexity": "high",
                "difficulty": "hard"
            },
            {
                "query": "What patterns can you identify in the politician's communication style?",
                "category": "analytical",
                "complexity": "high",
                "difficulty": "hard"
            },
            {
                "query": "Analyze the sentiment distribution across different policy areas",
                "category": "analytical",
                "complexity": "high",
                "difficulty": "hard"
            },
            {
                "query": "What are the key themes in the politician's public statements?",
                "category": "analytical",
                "complexity": "medium",
                "difficulty": "medium"
            },
            {
                "query": "How does the politician address criticism from opposition parties?",
                "category": "analytical",
                "expected_themes": ["Politics"],
                "complexity": "high",
                "difficulty": "hard"
            },
            {
                "query": "What evidence is there of the politician's problem-solving approach?",
                "category": "analytical",
                "expected_themes": ["Law & Governance"],
                "complexity": "high",
                "difficulty": "hard"
            },
            {
                "query": "Identify contradictions or changes in the politician's positions",
                "category": "analytical",
                "complexity": "high",
                "difficulty": "hard"
            },
            {
                "query": "What can we learn about the politician's priorities from their statements?",
                "category": "analytical",
                "complexity": "medium",
                "difficulty": "medium"
            },
            {
                "query": "How does the politician balance different stakeholder interests?",
                "category": "analytical",
                "complexity": "high",
                "difficulty": "hard"
            }
        ]
        
        return queries[:count]
    
    def _generate_temporal_queries(self, count: int) -> List[Dict[str, Any]]:
        """Generate temporal/time-based queries"""
        queries = [
            {
                "query": "What recent statements has the politician made?",
                "category": "temporal",
                "expected_temporal": "recent",
                "difficulty": "easy"
            },
            {
                "query": "Show me statements from 2024",
                "category": "temporal",
                "expected_filters": {"publish_date": "2024"},
                "difficulty": "easy"
            },
            {
                "query": "What prospective plans has the politician announced?",
                "category": "temporal",
                "expected_filters": {"temporal_focus": "Prospective"},
                "difficulty": "medium"
            },
            {
                "query": "Find statements looking back at past achievements",
                "category": "temporal",
                "expected_filters": {"temporal_focus": "Retrospective"},
                "difficulty": "medium"
            },
            {
                "query": "What current issues is the politician addressing?",
                "category": "temporal",
                "expected_filters": {"temporal_focus": "Contemporaneous"},
                "difficulty": "medium"
            },
            {
                "query": "Show me the politician's latest policy announcements",
                "category": "temporal",
                "expected_classifications": ["Policy"],
                "expected_temporal": "recent",
                "difficulty": "medium"
            },
            {
                "query": "What historical context does the politician reference?",
                "category": "temporal",
                "expected_filters": {"temporal_focus": "Retrospective"},
                "difficulty": "hard"
            },
            {
                "query": "Find statements about future development plans",
                "category": "temporal",
                "expected_filters": {"temporal_focus": "Prospective"},
                "expected_themes": ["Infrastructure & Development"],
                "difficulty": "medium"
            },
            {
                "query": "What ongoing initiatives has the politician mentioned?",
                "category": "temporal",
                "expected_filters": {"temporal_focus": "Contemporaneous"},
                "difficulty": "medium"
            },
            {
                "query": "Show me chronological progression of the politician's positions",
                "category": "temporal",
                "complexity": "high",
                "difficulty": "hard"
            }
        ]
        
        return queries[:count]
    
    def _generate_conversational_queries(self, count: int) -> List[Dict[str, Any]]:
        """Generate conversational/follow-up queries"""
        queries = [
            {
                "query": "Tell me about economic policies",
                "category": "conversational",
                "expected_themes": ["Economy & Finance"],
                "follow_up": "What about infrastructure too?",
                "difficulty": "easy"
            },
            {
                "query": "Show me positive statements",
                "category": "conversational",
                "expected_filters": {"sentiment": "Positive"},
                "follow_up": "Change to negative instead",
                "difficulty": "medium"
            },
            {
                "query": "Find political statements",
                "category": "conversational",
                "expected_themes": ["Politics"],
                "follow_up": "Also include social welfare",
                "difficulty": "medium"
            },
            {
                "query": "What about governance issues?",
                "category": "conversational",
                "expected_themes": ["Law & Governance"],
                "follow_up": "Start over and show me everything",
                "difficulty": "medium"
            },
            {
                "query": "Show me statements by the politician",
                "category": "conversational",
                "expected_filters": {"perspective": "By Politician"},
                "follow_up": "What did others say about them instead?",
                "difficulty": "medium"
            },
            {
                "query": "Find rhetoric statements",
                "category": "conversational",
                "expected_filters": {"classification": "Rhetoric"},
                "follow_up": "Remove that filter but keep everything else",
                "difficulty": "hard"
            },
            {
                "query": "What about recent statements?",
                "category": "conversational",
                "expected_temporal": "recent",
                "follow_up": "Include older ones too",
                "difficulty": "medium"
            },
            {
                "query": "Show me policy statements about economy",
                "category": "conversational",
                "expected_filters": {"classification": "Policy", "theme": ["Economy & Finance"]},
                "follow_up": "What about actions instead of policies?",
                "difficulty": "hard"
            },
            {
                "query": "Find neutral statements",
                "category": "conversational",
                "expected_filters": {"sentiment": "Neutral"},
                "follow_up": "Actually, show me positive ones",
                "difficulty": "medium"
            },
            {
                "query": "Tell me about infrastructure projects",
                "category": "conversational",
                "expected_themes": ["Infrastructure & Development"],
                "follow_up": "Clear all filters and start fresh",
                "difficulty": "medium"
            }
        ]
        
        return queries[:count]
    
    def _generate_edge_cases(self, count: int) -> List[Dict[str, Any]]:
        """Generate edge case queries to test robustness"""
        queries = [
            {
                "query": "",
                "category": "edge_case",
                "type": "empty_query",
                "difficulty": "edge"
            },
            {
                "query": "asdkjflaksjdf random text that makes no sense",
                "category": "edge_case",
                "type": "nonsense_query",
                "difficulty": "edge"
            },
            {
                "query": "What is the meaning of life and universe and everything?",
                "category": "edge_case",
                "type": "irrelevant_query",
                "difficulty": "edge"
            },
            {
                "query": "Show me show me show me show me show me show me",
                "category": "edge_case",
                "type": "repetitive_query",
                "difficulty": "edge"
            },
            {
                "query": "Find statements about something that definitely does not exist in the database like aliens from mars",
                "category": "edge_case",
                "type": "no_results_query",
                "difficulty": "edge"
            },
            {
                "query": "A" * 1000,  # Very long query
                "category": "edge_case",
                "type": "long_query",
                "difficulty": "edge"
            },
            {
                "query": "politician politician politician politician politician",
                "category": "edge_case",
                "type": "repetitive_keywords",
                "difficulty": "edge"
            },
            {
                "query": "!@#$%^&*()_+-=[]{}|;:,.<>?",
                "category": "edge_case",
                "type": "special_characters",
                "difficulty": "edge"
            },
            {
                "query": "Show me negative positive neutral statements about politics economy",
                "category": "edge_case",
                "type": "conflicting_filters",
                "difficulty": "edge"
            },
            {
                "query": "12345 67890 numbers only query",
                "category": "edge_case",
                "type": "numeric_query",
                "difficulty": "edge"
            }
        ]
        
        return queries[:count]
    
    def create_custom_test_cases(self, custom_queries: List[str]) -> List[Dict[str, Any]]:
        """Create test cases from custom query list"""
        test_cases = []
        
        for i, query in enumerate(custom_queries):
            test_case = {
                "query": query,
                "category": "custom",
                "test_id": f"custom_{i+1}",
                "difficulty": "unknown"
            }
            test_cases.append(test_case)
        
        return test_cases
    
    def save_test_suite(self, test_queries: List[Dict[str, Any]], filename: str = None) -> str:
        """Save test suite to JSON file"""
        try:
            if filename is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"test_suite_{timestamp}.json"
            
            # Create test suites directory
            test_dir = Path("test_suites")
            test_dir.mkdir(exist_ok=True)
            
            filepath = test_dir / filename
            
            # Add metadata
            test_suite_data = {
                "metadata": {
                    "created_at": datetime.now().isoformat(),
                    "total_queries": len(test_queries),
                    "categories": list(set(q.get("category", "unknown") for q in test_queries)),
                    "difficulty_distribution": self._get_difficulty_distribution(test_queries)
                },
                "test_queries": test_queries
            }
            
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(test_suite_data, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"Test suite saved to {filepath}")
            return str(filepath)
            
        except Exception as e:
            self.logger.error(f"Failed to save test suite: {e}")
            return ""
    
    def load_test_suite(self, filepath: str) -> List[Dict[str, Any]]:
        """Load test suite from JSON file"""
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            if "test_queries" in data:
                return data["test_queries"]
            else:
                # Assume it's a list of queries
                return data
                
        except Exception as e:
            self.logger.error(f"Failed to load test suite from {filepath}: {e}")
            return []
    
    def _get_difficulty_distribution(self, test_queries: List[Dict[str, Any]]) -> Dict[str, int]:
        """Get distribution of difficulty levels"""
        distribution = {}
        for query in test_queries:
            difficulty = query.get("difficulty", "unknown")
            distribution[difficulty] = distribution.get(difficulty, 0) + 1
        return distribution
    
    def get_baseline_test_suite(self) -> List[Dict[str, Any]]:
        """Get a baseline test suite for quick evaluation"""
        return [
            {
                "query": "What is the politician's stance on economic development?",
                "category": "baseline",
                "expected_themes": ["Economy & Finance"],
                "difficulty": "easy"
            },
            {
                "query": "Show me positive statements about politics",
                "category": "baseline",
                "expected_filters": {"sentiment": "Positive", "theme": ["Politics"]},
                "difficulty": "easy"
            },
            {
                "query": "Find statements about infrastructure projects in Ariyalur",
                "category": "baseline",
                "expected_themes": ["Infrastructure & Development"],
                "expected_location": "Ariyalur",
                "difficulty": "medium"
            },
            {
                "query": "What rhetorical statements has the politician made about the opposition?",
                "category": "baseline",
                "expected_filters": {"classification": "Rhetoric"},
                "expected_themes": ["Politics"],
                "difficulty": "medium"
            },
            {
                "query": "How has the politician's approach to governance evolved?",
                "category": "baseline",
                "expected_themes": ["Law & Governance"],
                "complexity": "high",
                "difficulty": "hard"
            }
        ]


if __name__ == "__main__":
    # Test the test suite generator
    generator = TestSuiteGenerator()
    
    # Generate comprehensive test suite
    test_suite = generator.generate_comprehensive_test_suite(num_queries_per_category=5)
    
    print(f"Generated {len(test_suite)} test queries")
    
    # Show distribution
    categories = {}
    difficulties = {}
    
    for query in test_suite:
        cat = query.get("category", "unknown")
        diff = query.get("difficulty", "unknown")
        
        categories[cat] = categories.get(cat, 0) + 1
        difficulties[diff] = difficulties.get(diff, 0) + 1
    
    print(f"Categories: {categories}")
    print(f"Difficulties: {difficulties}")
    
    # Save test suite
    filepath = generator.save_test_suite(test_suite)
    print(f"Test suite saved to: {filepath}")
