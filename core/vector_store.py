"""
Vector Store (ChromaDB Wrapper)
================================

Manages the ChromaDB vector database for storing and querying
document chunk embeddings.

Design Choice: Option B — Single collection with metadata filtering.
- One collection named "wikipedia_chunks"
- Each chunk has metadata: entity_name, entity_type (person/place), chunk_index, source_url
- Queries can filter by entity_type to route person vs place queries
- This is simpler than maintaining two separate collections
- Supports mixed queries (both person and place) in a single call
- More scalable if additional entity types are added in the future
"""

import os
import chromadb

import config


class VectorStore:
    """ChromaDB vector store for Wikipedia chunk embeddings."""

    def __init__(self, persist_dir: str = None):
        """
        Initialize the vector store with persistent storage.

        Args:
            persist_dir: Directory for ChromaDB persistent storage.
        """
        persist_dir = persist_dir or config.CHROMA_DIR
        os.makedirs(persist_dir, exist_ok=True)

        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=config.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}  # Use cosine similarity
        )

    def add_chunks(self, chunks: list, embeddings: list, source_url: str = ""):
        """
        Add document chunks with their embeddings to the vector store.

        Args:
            chunks: List of chunk dicts (from chunker) with 'text', 'entity_name', 'entity_type', 'index'
            embeddings: List of embedding vectors corresponding to each chunk
            source_url: Wikipedia URL for the entity
        """
        ids = []
        documents = []
        metadatas = []

        for chunk, embedding in zip(chunks, embeddings):
            chunk_id = f"{chunk['entity_name']}_{chunk['index']}"
            ids.append(chunk_id)
            documents.append(chunk["text"])
            metadatas.append({
                "entity_name": chunk["entity_name"],
                "entity_type": chunk["entity_type"],
                "chunk_index": chunk["index"],
                "source_url": source_url,
            })

        # Upsert to handle re-ingestion gracefully
        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

    def query(self, query_embedding: list, entity_type: str = None,
              n_results: int = None, entity_names: list = None) -> list:
        """
        Query the vector store for similar chunks.

        Args:
            query_embedding: The embedding vector of the query.
            entity_type: Filter by entity type ('person', 'place', or None for both).
            n_results: Number of results to return.
            entity_names: Optional list of specific entity names to filter by.

        Returns:
            List of dicts with keys: 'text', 'entity_name', 'entity_type',
            'chunk_index', 'source_url', 'distance'
        """
        n_results = n_results or config.TOP_K

        # Build metadata filter
        where_filter = None
        if entity_type and entity_names:
            where_filter = {
                "$and": [
                    {"entity_type": {"$eq": entity_type}},
                    {"entity_name": {"$in": entity_names}},
                ]
            }
        elif entity_type:
            where_filter = {"entity_type": {"$eq": entity_type}}
        elif entity_names:
            where_filter = {"entity_name": {"$in": entity_names}}

        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where=where_filter,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as e:
            # If filter returns no results, try without filter
            if "not enough" in str(e).lower() or "no results" in str(e).lower():
                results = self.collection.query(
                    query_embeddings=[query_embedding],
                    n_results=n_results,
                    include=["documents", "metadatas", "distances"],
                )
            else:
                raise

        # Format results
        formatted = []
        if results and results["ids"] and results["ids"][0]:
            for i in range(len(results["ids"][0])):
                formatted.append({
                    "text": results["documents"][0][i],
                    "entity_name": results["metadatas"][0][i].get("entity_name", ""),
                    "entity_type": results["metadatas"][0][i].get("entity_type", ""),
                    "chunk_index": results["metadatas"][0][i].get("chunk_index", 0),
                    "source_url": results["metadatas"][0][i].get("source_url", ""),
                    "distance": results["distances"][0][i],
                })

        return formatted

    def get_stats(self) -> dict:
        """Get statistics about the vector store."""
        count = self.collection.count()
        return {
            "total_chunks": count,
            "collection_name": config.COLLECTION_NAME,
        }

    def delete_entity(self, entity_name: str):
        """Delete all chunks for a specific entity."""
        # Get IDs for this entity
        results = self.collection.get(
            where={"entity_name": {"$eq": entity_name}},
            include=[],
        )
        if results["ids"]:
            self.collection.delete(ids=results["ids"])

    def clear(self):
        """Delete the entire collection and recreate it."""
        self.client.delete_collection(config.COLLECTION_NAME)
        self.collection = self.client.get_or_create_collection(
            name=config.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )
