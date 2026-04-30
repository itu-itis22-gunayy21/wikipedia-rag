"""
Wikipedia Data Ingestion Script
================================

Fetches Wikipedia pages for all configured entities (people and places),
chunks them, generates local embeddings, and stores everything in
ChromaDB and SQLite.

Usage:
    python ingest.py

The script is idempotent — it skips entities that have already been ingested.
Run with --force to re-ingest all entities.
"""

import sys
import os
import time

# Fix Windows console encoding for emoji/unicode output
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# Ensure project root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from core.database import Database
from core.wikipedia_client import fetch_wikipedia_page
from core.chunker import chunk_document
from core.embeddings import get_embedding, test_embedding_connection
from core.vector_store import VectorStore


def ingest_entity(name: str, entity_type: str, db: Database,
                  vector_store: VectorStore, force: bool = False) -> bool:
    """
    Ingest a single Wikipedia entity.

    Args:
        name: Entity name (e.g., "Albert Einstein")
        entity_type: "person" or "place"
        db: Database instance
        vector_store: VectorStore instance
        force: If True, re-ingest even if already done

    Returns:
        True if successful, False if failed.
    """
    # Check if already ingested
    if not force and db.is_entity_ingested(name):
        print(f"  ⏭️  Skipping '{name}' (already ingested)")
        return True

    try:
        # Step 1: Fetch from Wikipedia
        print(f"  📥 Fetching Wikipedia page for '{name}'...")
        page = fetch_wikipedia_page(name)
        text = page["text"]
        url = page["url"]
        print(f"      Retrieved {len(text)} characters")

        # Step 2: Chunk the document
        print(f"  ✂️  Chunking document...")
        chunks = chunk_document(
            entity_name=name,
            entity_type=entity_type,
            text=text,
            chunk_size=config.CHUNK_SIZE,
            overlap=config.CHUNK_OVERLAP,
        )
        print(f"      Created {len(chunks)} chunks")

        # Step 3: Generate embeddings
        print(f"  🧮 Generating embeddings...")
        embeddings = []
        for i, chunk in enumerate(chunks):
            emb = get_embedding(chunk["text"])
            embeddings.append(emb)
            # Progress indicator for large documents
            if (i + 1) % 10 == 0:
                print(f"      Embedded {i + 1}/{len(chunks)} chunks...")

        # Step 4: Store in vector database
        print(f"  💾 Storing in vector database...")
        vector_store.add_chunks(chunks, embeddings, source_url=url)

        # Step 5: Store metadata in SQLite
        db.add_entity(name, entity_type, url=url, raw_text=text)
        db.add_chunks(name, chunks)
        db.update_chunk_count(name, len(chunks))

        print(f"  ✅ Successfully ingested '{name}' ({len(chunks)} chunks)")
        return True

    except Exception as e:
        print(f"  ❌ Failed to ingest '{name}': {e}")
        db.mark_failed(name, entity_type)
        return False


def run_ingestion(force: bool = False):
    """
    Run the full ingestion pipeline for all configured entities.

    Args:
        force: If True, re-ingest all entities even if already done.
    """
    print("=" * 60)
    print("  Wikipedia RAG — Data Ingestion")
    print("=" * 60)
    print()

    # Check Ollama connection
    print("🔌 Checking Ollama connection...")
    if not test_embedding_connection():
        print("❌ Cannot connect to Ollama embedding model.")
        print(f"   Make sure Ollama is running at {config.OLLAMA_BASE_URL}")
        print(f"   Run: ollama pull {config.EMBEDDING_MODEL}")
        sys.exit(1)
    print("✅ Ollama embedding model is ready")
    print()

    # Initialize components
    db = Database(config.SQLITE_DB)
    vector_store = VectorStore()

    # Track results
    total = len(config.PEOPLE) + len(config.PLACES)
    success = 0
    failed = 0
    skipped = 0
    start_time = time.time()

    # Ingest people
    print(f"👤 Ingesting {len(config.PEOPLE)} people...")
    print("-" * 40)
    for name in config.PEOPLE:
        if not force and db.is_entity_ingested(name):
            skipped += 1
            print(f"  ⏭️  Skipping '{name}' (already ingested)")
            continue
        if ingest_entity(name, "person", db, vector_store, force):
            success += 1
        else:
            failed += 1
        print()

    # Ingest places
    print(f"\n🏛️  Ingesting {len(config.PLACES)} places...")
    print("-" * 40)
    for name in config.PLACES:
        if not force and db.is_entity_ingested(name):
            skipped += 1
            print(f"  ⏭️  Skipping '{name}' (already ingested)")
            continue
        if ingest_entity(name, "place", db, vector_store, force):
            success += 1
        else:
            failed += 1
        print()

    # Summary
    elapsed = time.time() - start_time
    stats = vector_store.get_stats()

    print("=" * 60)
    print("  Ingestion Complete")
    print("=" * 60)
    print(f"  Total entities:    {total}")
    print(f"  Newly ingested:    {success}")
    print(f"  Skipped (cached):  {skipped}")
    print(f"  Failed:            {failed}")
    print(f"  Total chunks:      {stats['total_chunks']}")
    print(f"  Time elapsed:      {elapsed:.1f}s")
    print("=" * 60)

    if failed > 0:
        print(f"\n⚠️  {failed} entities failed to ingest. Check the errors above.")


if __name__ == "__main__":
    force = "--force" in sys.argv
    if force:
        print("🔄 Force mode: re-ingesting all entities\n")
    run_ingestion(force=force)
