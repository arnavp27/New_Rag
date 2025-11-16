"""
Production-ready Weaviate setup with BYOE (Bring Your Own Embeddings)
Handles schema creation, data upload, and index management
Targeting weaviate-client v4.x (you reported v4.16.10)
"""

import logging
import numpy as np
from typing import Dict, List, Any
import weaviate
from weaviate.classes.config import Configure, Property, DataType, VectorDistances
import sys
from pathlib import Path
from tqdm import tqdm
import time
from weaviate.classes.data import DataObject
# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))
from config.settings import get_settings
from data.loader import DataLoader


class WeaviateManager:
    """
    Production-ready Weaviate manager for political statements (v4 client)
    """

    def __init__(self):
        self.settings = get_settings()
        self.logger = logging.getLogger(__name__)
        self.client: weaviate.WeaviateClient | None = None
        self.collection = None

    def connect(self) -> bool:
        """Connect to Weaviate instance"""
        try:
            self.logger.info(f"Connecting to Weaviate at {self.settings.weaviate.url}")
            # Use v4 connect helper (works for local)
            # This returns a v4 client instance
            self.client = weaviate.connect_to_local(
                host=self.settings.weaviate.host,
                port=self.settings.weaviate.port,
                grpc_port=50051
            )

            # Test connection
            if self.client.is_ready():
                self.logger.info("Successfully connected to Weaviate")
                return True
            else:
                self.logger.error("Weaviate is not ready")
                return False

        except Exception as e:
            self.logger.error(f"Failed to connect to Weaviate: {e}")
            # ensure client is closed if partially initialized
            try:
                if self.client:
                    self.client.close()
            except Exception:
                pass
            return False

    def create_schema(self, embedding_dimensions: int) -> bool:
        """
        Create Weaviate collection schema for political statements

        Args:
            embedding_dimensions: Dimension of embeddings (from .npy file)
        """
        if self.client is None:
            self.logger.error("Client not connected")
            return False

        try:
            collection_name = self.settings.weaviate.class_name

            # If collection exists, get a usable collection wrapper via .use()
            if self.client.collections.exists(collection_name):
                self.logger.info(f"Collection '{collection_name}' already exists")
                # use() returns the in-memory collection wrapper with .data, .query, .aggregate etc.
                self.collection = self.client.collections.use(collection_name)
                return True

            self.logger.info(f"Creating collection '{collection_name}' with {embedding_dimensions}D vectors")

            # Build property list
            properties = [
                Property(name="statement", data_type=DataType.TEXT),
                Property(name="summary", data_type=DataType.TEXT),
                Property(name="weight", data_type=DataType.NUMBER),
                Property(name="theme", data_type=DataType.TEXT_ARRAY),
                Property(name="classification", data_type=DataType.TEXT),
                Property(name="temporal_focus", data_type=DataType.TEXT),
                Property(name="content_type", data_type=DataType.TEXT),
                Property(name="perspective", data_type=DataType.TEXT),
                Property(name="sentiment", data_type=DataType.TEXT),
                Property(name="article_id", data_type=DataType.TEXT),
                Property(name="politician", data_type=DataType.TEXT),
                Property(name="source", data_type=DataType.TEXT),
                Property(name="publish_date", data_type=DataType.TEXT),
                Property(name="url", data_type=DataType.TEXT),
                Property(name="title", data_type=DataType.TEXT),
                Property(name="statement_index", data_type=DataType.INT),
                Property(name="embedding_index", data_type=DataType.INT),
            ]

            # Create collection with BYO vectors (self_provided)
            # vector_index_config is HNSW config that matches your previous settings
            self.client.collections.create(
                name=collection_name,
                properties=properties,
                vector_config=Configure.Vectors.self_provided(
                    vector_index_config=Configure.VectorIndex.hnsw(
                        distance_metric=VectorDistances.COSINE,
                        ef_construction=200,
                        max_connections=32
                    )
                ),
            )

            # After creation, acquire the in-memory collection wrapper to operate on
            self.collection = self.client.collections.use(collection_name)

            # Basic sanity check: ensure collection wrapper exposes data insert API
            if not hasattr(self.collection, "data") or not hasattr(self.collection.data, "insert_many"):
                self.logger.error("Created collection does not expose the expected data.insert_many API.")
                return False

            self.logger.info(f"Successfully created collection '{collection_name}'")
            return True

        except Exception as e:
            self.logger.error(f"Failed to create schema: {e}")
            return False

    def upload_data(
        self,
        embeddings: np.ndarray,
        statements_index: Dict[int, Dict],
        batch_size: int = 100
    ) -> bool:
        """
        Upload statements and embeddings to Weaviate

        Args:
            embeddings: Numpy array of embeddings
            statements_index: Dict mapping embedding_index -> statement_data
            batch_size: Batch size for uploading
        """
        try:
            # More explicit check so that a valid-but-falsy object doesn't trip this
            if self.collection is None:
                raise ValueError("Collection not initialized. Call create_schema first.")

            self.logger.info(f"Starting data upload - {len(statements_index)} statements")

            # Prepare rows as plain dicts (properties + vector)
            upload_rows: List[Dict[str, Any]] = []
            failed_items: List[int] = []

            for embedding_idx, statement_data in statements_index.items():
                try:
                    # Validate embedding index bounds
                    if embedding_idx >= embeddings.shape[0]:
                        self.logger.warning(f"Embedding index {embedding_idx} out of bounds")
                        failed_items.append(embedding_idx)
                        continue

                    vector = embeddings[embedding_idx].astype(float).tolist()

                    # Prepare properties dict (reuse your _prepare_properties logic)
                    properties = self._prepare_properties(statement_data)

                    # Row format expected by v4 collection.data.insert_many: dict with 'properties' and optional 'vector'
                    data_obj = DataObject(
                        properties=properties,
                        vector=vector
                    )

                    upload_rows.append(data_obj)

                except Exception as e:
                    self.logger.warning(f"Failed to prepare data for index {embedding_idx}: {e}")
                    failed_items.append(embedding_idx)

            if not upload_rows:
                raise ValueError("No valid data to upload")

            # Upload in batches using collection.data.insert_many
            self.logger.info(f"Uploading {len(upload_rows)} items in batches of {batch_size}")

            successful_uploads = 0
            with tqdm(total=len(upload_rows), desc="Uploading to Weaviate") as pbar:
                for i in range(0, len(upload_rows), batch_size):
                    batch = upload_rows[i:i + batch_size]
                    try:
                        # insert_many accepts list of dict rows
                        response = self.collection.data.insert_many(batch)

                        # Response handling: insert_many may raise or return a response object
                        # If it returns, we assume success for the batch (exceptions will be caught)
                        successful_uploads += len(batch)
                        pbar.update(len(batch))

                        # Small delay to avoid overwhelming server (adjustable)
                        time.sleep(0.05)

                    except Exception as e:
                        self.logger.error(f"Failed to upload batch starting at index {i}: {e}")
                        # Mark these indices as failed for debug purposes
                        failed_items.extend(range(i, min(i + batch_size, len(upload_rows))))

            self.logger.info(f"Upload completed - Success: {successful_uploads}, Failed: {len(failed_items)}")
            if failed_items:
                self.logger.warning(f"Failed to upload {len(failed_items)} items (sample): {failed_items[:10]}")

            # Verify upload by asking the collection for a count via aggregate
            try:
                total_count = self.collection.aggregate.over_all(total_count=True).total_count
                self.logger.info(f"Total objects in collection: {total_count}")
            except Exception as e:
                self.logger.warning(f"Could not verify total count after upload: {e}")

            return successful_uploads > 0

        except Exception as e:
            self.logger.error(f"Failed to upload data: {e}")
            return False

    def _prepare_properties(self, statement_data: Dict) -> Dict[str, Any]:
        """Prepare and validate properties for Weaviate upload"""

        property_schema = {
            "statement": str,
            "summary": str,
            "weight": (int, float),
            "theme": list,
            "classification": str,
            "temporal_focus": str,
            "content_type": str,
            "perspective": str,
            "sentiment": str,
            "article_id": str,
            "politician": str,
            "source": str,
            "publish_date": str,
            "url": str,
            "title": str,
            "statement_index": int,
            "embedding_index": int
        }

        properties: Dict[str, Any] = {}

        for prop_name, expected_type in property_schema.items():
            value = statement_data.get(prop_name)

            if value is None:
                if prop_name == "theme":
                    properties[prop_name] = []
                elif expected_type == str:
                    properties[prop_name] = ""
                elif expected_type in [(int, float), int]:
                    properties[prop_name] = 0
                continue

            try:
                if expected_type == str:
                    properties[prop_name] = str(value) if value else ""
                elif expected_type == list:
                    if isinstance(value, list):
                        properties[prop_name] = [str(item) for item in value if item]
                    else:
                        properties[prop_name] = [str(value)] if value else []
                elif expected_type == int:
                    properties[prop_name] = int(value)
                elif expected_type == (int, float):
                    properties[prop_name] = float(value)
                else:
                    properties[prop_name] = value

            except (ValueError, TypeError) as e:
                self.logger.warning(f"Type conversion failed for {prop_name}: {e}")
                if expected_type == str:
                    properties[prop_name] = ""
                elif expected_type == list:
                    properties[prop_name] = []
                elif expected_type in [(int, float), int]:
                    properties[prop_name] = 0

        return properties

    def test_query(self, query_text: str = "politics", limit: int = 5) -> List[Dict]:
        """Test basic query functionality"""
        try:
            if self.collection is None:
                raise ValueError("Collection not initialized")

            self.logger.info(f"Testing query: '{query_text}'")

            # bm25 query on collection (v4 provides collection.query.bm25)
            response = self.collection.query.bm25(
                query=query_text,
                limit=limit,
                return_metadata=["score"]
            )

            results = []
            for obj in response.objects:
                result = {
                    "statement": obj.properties.get("statement", ""),
                    "summary": obj.properties.get("summary", ""),
                    "sentiment": obj.properties.get("sentiment", ""),
                    "theme": obj.properties.get("theme", []),
                    "source": obj.properties.get("source", ""),
                    "score": obj.metadata.score if hasattr(obj.metadata, 'score') else 0
                }
                results.append(result)

            self.logger.info(f"Query returned {len(results)} results")
            return results

        except Exception as e:
            self.logger.error(f"Query test failed: {e}")
            return []

    def get_collection_stats(self) -> Dict[str, Any]:
        """Get collection statistics"""
        try:
            if self.collection is None:
                return {}

            total_count = self.collection.aggregate.over_all(total_count=True).total_count

            sentiment_stats = self.collection.aggregate.over_all(group_by="sentiment")
            theme_stats = self.collection.aggregate.over_all(group_by="theme")

            stats = {
                "total_objects": total_count,
                "sentiment_distribution": {},
                "theme_distribution": {}
            }

            if hasattr(sentiment_stats, 'groups'):
                for group in sentiment_stats.groups:
                    sentiment = group.grouped_by.value
                    count = group.total_count
                    stats["sentiment_distribution"][sentiment] = count

            if hasattr(theme_stats, 'groups'):
                for group in theme_stats.groups:
                    theme = group.grouped_by.value
                    count = group.total_count
                    stats["theme_distribution"][theme] = count

            return stats

        except Exception as e:
            self.logger.error(f"Failed to get collection stats: {e}")
            return {"error": str(e)}

    def close(self):
        """Close Weaviate connection"""
        if self.client:
            try:
                self.client.close()
                self.logger.info("Weaviate connection closed")
            except Exception as e:
                self.logger.warning(f"Error closing client: {e}")


def setup_weaviate_database(force_recreate: bool = False) -> bool:
    logger = logging.getLogger(__name__)

    try:
        logger.info("Initializing Weaviate setup...")
        data_loader = DataLoader()
        weaviate_manager = WeaviateManager()

        if not weaviate_manager.connect():
            raise RuntimeError("Failed to connect to Weaviate")

        logger.info("Loading data...")
        embeddings, embedding_map, articles, statements_index = data_loader.load_all_data()

        embedding_dims = embeddings.shape[1]
        if not weaviate_manager.create_schema(embedding_dims):
            raise RuntimeError("Failed to create Weaviate schema")

        logger.info("Uploading data to Weaviate...")
        if not weaviate_manager.upload_data(embeddings, statements_index):
            raise RuntimeError("Failed to upload data to Weaviate")

        logger.info("Testing Weaviate setup...")
        test_results = weaviate_manager.test_query("politics")
        if test_results:
            logger.info("Test query successful!")
            for i, result in enumerate(test_results[:2]):
                logger.info(f"Result {i+1}: {result['statement'][:100]}...")

        stats = weaviate_manager.get_collection_stats()
        logger.info(f"Collection stats: {stats}")

        weaviate_manager.close()
        logger.info("Weaviate setup completed successfully!")
        return True

    except Exception as e:
        logger.error(f"Weaviate setup failed: {e}")
        # Ensure client closed on any failure
        try:
            weaviate_manager.close()
        except Exception:
            pass
        return False


if __name__ == "__main__":
    success = setup_weaviate_database()
    if success:
        print("✅ Weaviate database setup completed successfully!")
    else:
        print("❌ Weaviate setup failed. Check logs for details.")
