"""
Production-ready data loading system for embeddings, mappings, and articles
Handles validation, caching, and error recovery
"""

import json
import numpy as np
import logging
from typing import Dict, List, Any, Tuple, Optional
from pathlib import Path
from dataclasses import dataclass
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))
from config.settings import get_settings


@dataclass
class DataStats:
    """Statistics about loaded data"""
    total_articles: int
    total_statements: int
    embedding_dimensions: int
    average_statements_per_article: float
    themes_distribution: Dict[str, int]
    sentiment_distribution: Dict[str, int]


class DataLoader:
    """
    Production-ready data loader with validation and caching
    """
    
    def __init__(self):
        self.settings = get_settings()
        self.logger = logging.getLogger(__name__)
        
        # Cached data
        self._embeddings = None
        self._embedding_map = None
        self._articles = None
        self._statements_index = None
        
    def load_all_data(self) -> Tuple[np.ndarray, Dict, List[Dict], Dict]:
        """
        Load all data components with validation
        
        Returns:
            Tuple of (embeddings, embedding_map, articles, statements_index)
        """
        self.logger.info("Loading all data components...")
        
        # Load components
        embeddings = self.load_embeddings()
        embedding_map = self.load_embedding_map()
        articles = self.load_articles()
        
        # Validate consistency
        self._validate_data_consistency(embeddings, embedding_map, articles)
        
        # Build statements index
        statements_index = self._build_statements_index(articles, embedding_map)
        
        # Generate statistics
        stats = self._generate_statistics(articles, embeddings)
        self._log_statistics(stats)
        
        self.logger.info("All data loaded and validated successfully")
        
        return embeddings, embedding_map, articles, statements_index
    
    def load_embeddings(self) -> np.ndarray:
        """Load pre-computed embeddings from .npy file"""
        if self._embeddings is not None:
            return self._embeddings
        
        embeddings_path = self.settings.paths.embeddings_path
        
        try:
            self.logger.info(f"Loading embeddings from: {embeddings_path}")
            embeddings = np.load(embeddings_path)
            
            self.logger.info(
                f"Loaded embeddings - Shape: {embeddings.shape}, "
                f"Dtype: {embeddings.dtype}, Size: {embeddings.nbytes / 1024 / 1024:.2f} MB"
            )
            
            # Validate embeddings
            if embeddings.ndim != 2:
                raise ValueError(f"Embeddings should be 2D, got {embeddings.ndim}D")
            
            if embeddings.shape[0] == 0:
                raise ValueError("No embeddings found in file")
            
            self._embeddings = embeddings
            return embeddings
            
        except Exception as e:
            self.logger.error(f"Failed to load embeddings: {e}")
            raise
    
    def load_embedding_map(self) -> Dict[str, Dict]:
        """Load embedding mapping from JSON file"""
        if self._embedding_map is not None:
            return self._embedding_map
        
        map_path = self.settings.paths.embedding_map_path
        
        try:
            self.logger.info(f"Loading embedding map from: {map_path}")
            
            with open(map_path, 'r', encoding='utf-8') as f:
                embedding_map = json.load(f)
            
            # Validate structure
            if not isinstance(embedding_map, dict):
                raise ValueError("Embedding map should be a dictionary")
            
            total_indices = sum(
                len(data.get("statement_indices", [])) 
                for data in embedding_map.values()
            )
            
            self.logger.info(
                f"Loaded embedding map - Articles: {len(embedding_map)}, "
                f"Total statement indices: {total_indices}"
            )
            
            self._embedding_map = embedding_map
            return embedding_map
            
        except Exception as e:
            self.logger.error(f"Failed to load embedding map: {e}")
            raise
    
    def load_articles(self) -> List[Dict[str, Any]]:
        """Load articles from JSON file"""
        if self._articles is not None:
            return self._articles
        
        articles_path = self.settings.paths.source_article_path
        
        try:
            self.logger.info(f"Loading articles from: {articles_path}")
            
            with open(articles_path, 'r', encoding='utf-8') as f:
                articles = json.load(f)
            
            # Validate structure
            if not isinstance(articles, list):
                raise ValueError("Articles should be a list")
            
            if len(articles) == 0:
                raise ValueError("No articles found")
            
            # Validate article structure
            required_fields = ["article_id", "statements"]
            for i, article in enumerate(articles[:5]):  # Check first 5
                for field in required_fields:
                    if field not in article:
                        raise ValueError(f"Missing required field '{field}' in article {i}")
            
            total_statements = sum(len(article.get("statements", [])) for article in articles)
            
            self.logger.info(
                f"Loaded articles - Count: {len(articles)}, "
                f"Total statements: {total_statements}"
            )
            
            self._articles = articles
            return articles
            
        except Exception as e:
            self.logger.error(f"Failed to load articles: {e}")
            raise
    
    def _validate_data_consistency(
        self, 
        embeddings: np.ndarray, 
        embedding_map: Dict, 
        articles: List[Dict]
    ):
        """Validate consistency between all data components"""
        self.logger.info("Validating data consistency...")
        
        # Check article IDs match
        article_ids_from_articles = {article["article_id"] for article in articles}
        article_ids_from_map = set(embedding_map.keys())
        
        if article_ids_from_articles != article_ids_from_map:
            missing_in_map = article_ids_from_articles - article_ids_from_map
            missing_in_articles = article_ids_from_map - article_ids_from_articles
            
            error_msg = []
            if missing_in_map:
                error_msg.append(f"Missing in embedding map: {list(missing_in_map)[:5]}")
            if missing_in_articles:
                error_msg.append(f"Missing in articles: {list(missing_in_articles)[:5]}")
            
            raise ValueError(f"Article ID mismatch: {'; '.join(error_msg)}")
        
        # Check statement counts match
        for article in articles:
            article_id = article["article_id"]
            statements_count = len(article.get("statements", []))
            
            if article_id in embedding_map:
                indices_count = len(embedding_map[article_id].get("statement_indices", []))
                
                if statements_count != indices_count:
                    raise ValueError(
                        f"Statement count mismatch for {article_id}: "
                        f"Article has {statements_count}, map has {indices_count}"
                    )
        
        # Check embedding indices are valid
        total_indices = []
        for data in embedding_map.values():
            total_indices.extend(data.get("statement_indices", []))
        
        max_index = max(total_indices) if total_indices else 0
        if max_index >= embeddings.shape[0]:
            raise ValueError(
                f"Invalid embedding index {max_index}, "
                f"embeddings only have {embeddings.shape[0]} rows"
            )
        
        self.logger.info("Data consistency validation passed")
    
    def _build_statements_index(
        self, 
        articles: List[Dict], 
        embedding_map: Dict
    ) -> Dict[int, Dict]:
        """
        Build index mapping embedding indices to statement data
        
        Returns:
            Dict mapping embedding_index -> statement_data
        """
        self.logger.info("Building statements index...")
        
        statements_index = {}
        
        for article in articles:
            article_id = article["article_id"]
            statements = article.get("statements", [])
            
            if article_id not in embedding_map:
                continue
            
            indices = embedding_map[article_id].get("statement_indices", [])
            
            for stmt_idx, embedding_idx in enumerate(indices):
                if stmt_idx < len(statements):
                    statement_data = statements[stmt_idx].copy()
                    
                    # Add article metadata
                    statement_data.update({
                        "article_id": article_id,
                        "politician": article.get("politician", ""),
                        "source": article.get("source", ""),
                        "publish_date": article.get("publish_date", ""),
                        "url": article.get("url", ""),
                        "title": article.get("title", ""),
                        "statement_index": stmt_idx,
                        "embedding_index": embedding_idx
                    })
                    
                    statements_index[embedding_idx] = statement_data
        
        self.logger.info(f"Built statements index with {len(statements_index)} entries")
        return statements_index
    
    def _generate_statistics(self, articles: List[Dict], embeddings: np.ndarray) -> DataStats:
        """Generate comprehensive data statistics"""
        
        total_statements = 0
        themes_count = {}
        sentiment_count = {}
        
        for article in articles:
            statements = article.get("statements", [])
            total_statements += len(statements)
            
            for statement in statements:
                # Count themes
                themes = statement.get("theme", [])
                if isinstance(themes, list):
                    for theme in themes:
                        themes_count[theme] = themes_count.get(theme, 0) + 1
                elif themes:  # Single theme as string
                    themes_count[themes] = themes_count.get(themes, 0) + 1
                
                # Count sentiments
                sentiment = statement.get("sentiment", "Unknown")
                sentiment_count[sentiment] = sentiment_count.get(sentiment, 0) + 1
        
        avg_statements = total_statements / len(articles) if articles else 0
        
        return DataStats(
            total_articles=len(articles),
            total_statements=total_statements,
            embedding_dimensions=embeddings.shape[1] if embeddings.ndim > 1 else 0,
            average_statements_per_article=avg_statements,
            themes_distribution=themes_count,
            sentiment_distribution=sentiment_count
        )
    
    def _log_statistics(self, stats: DataStats):
        """Log comprehensive data statistics"""
        self.logger.info("=" * 50)
        self.logger.info("DATA STATISTICS")
        self.logger.info("=" * 50)
        self.logger.info(f"Total Articles: {stats.total_articles}")
        self.logger.info(f"Total Statements: {stats.total_statements}")
        self.logger.info(f"Embedding Dimensions: {stats.embedding_dimensions}")
        self.logger.info(f"Avg Statements per Article: {stats.average_statements_per_article:.2f}")
        
        self.logger.info("\nTheme Distribution:")
        for theme, count in sorted(stats.themes_distribution.items(), key=lambda x: x[1], reverse=True):
            percentage = (count / stats.total_statements) * 100
            self.logger.info(f"  {theme}: {count} ({percentage:.1f}%)")
        
        self.logger.info("\nSentiment Distribution:")
        for sentiment, count in sorted(stats.sentiment_distribution.items(), key=lambda x: x[1], reverse=True):
            percentage = (count / stats.total_statements) * 100
            self.logger.info(f"  {sentiment}: {count} ({percentage:.1f}%)")
        
        self.logger.info("=" * 50)
    
    def get_statement_by_embedding_index(self, index: int) -> Optional[Dict]:
        """Get statement data by embedding index"""
        if self._statements_index is None:
            _, _, _, self._statements_index = self.load_all_data()
        
        return self._statements_index.get(index)
    
    def get_statements_by_filters(self, filters: Dict[str, Any]) -> List[Dict]:
        """Get statements matching specific filters"""
        if self._statements_index is None:
            _, _, _, self._statements_index = self.load_all_data()
        
        matching_statements = []
        
        for statement in self._statements_index.values():
            if self._statement_matches_filters(statement, filters):
                matching_statements.append(statement)
        
        return matching_statements
    
    def _statement_matches_filters(self, statement: Dict, filters: Dict[str, Any]) -> bool:
        """Check if statement matches given filters"""
        for filter_key, filter_value in filters.items():
            statement_value = statement.get(filter_key)
            
            if isinstance(filter_value, list):
                # For list filters (like themes), check overlap
                if isinstance(statement_value, list):
                    if not any(item in statement_value for item in filter_value):
                        return False
                else:
                    if statement_value not in filter_value:
                        return False
            else:
                # For single value filters
                if isinstance(statement_value, list):
                    if filter_value not in statement_value:
                        return False
                else:
                    if statement_value != filter_value:
                        return False
        
        return True


if __name__ == "__main__":
    # Test the data loader
    try:
        loader = DataLoader()
        
        # Test individual loading
        print("Testing individual data loading...")
        
        embeddings = loader.load_embeddings()
        print(f"Embeddings shape: {embeddings.shape}")
        
        embedding_map = loader.load_embedding_map()
        print(f"Embedding map articles: {len(embedding_map)}")
        
        articles = loader.load_articles()
        print(f"Articles count: {len(articles)}")
        
        # Test full loading
        print("\nTesting full data loading...")
        embeddings, embedding_map, articles, statements_index = loader.load_all_data()
        
        print(f"Statements index size: {len(statements_index)}")
        
        # Test filtering
        print("\nTesting filtering...")
        positive_statements = loader.get_statements_by_filters({"sentiment": "Positive"})
        print(f"Positive statements: {len(positive_statements)}")
        
        politics_statements = loader.get_statements_by_filters({"theme": ["Politics"]})
        print(f"Politics statements: {len(politics_statements)}")
        
        print("\nData loading test completed successfully!")
        
    except Exception as e:
        print(f"Error testing data loader: {e}")
        import traceback
        traceback.print_exc()
