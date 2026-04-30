"""
SQLite Database Layer
======================

Stores metadata about ingested Wikipedia entities:
- Entity name, type, URL, raw text
- Ingestion status and timestamps
- Chunk metadata for reference

Uses Python's built-in sqlite3 module (no external dependency).
"""

import sqlite3
import os
from datetime import datetime


class Database:
    """SQLite database for storing Wikipedia entity metadata."""

    def __init__(self, db_path: str):
        """Initialize database connection and create tables if needed."""
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.db_path = db_path
        self._create_tables()

    def _get_connection(self) -> sqlite3.Connection:
        """Get a new database connection."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _create_tables(self):
        """Create database tables if they don't exist."""
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS entities (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                type TEXT NOT NULL CHECK(type IN ('person', 'place')),
                url TEXT,
                raw_text TEXT,
                chunk_count INTEGER DEFAULT 0,
                ingested_at TIMESTAMP,
                status TEXT DEFAULT 'pending' CHECK(status IN ('pending', 'ingested', 'failed'))
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                entity_name TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                chunk_text TEXT NOT NULL,
                char_start INTEGER,
                char_end INTEGER,
                FOREIGN KEY (entity_name) REFERENCES entities(name)
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS query_cache (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query TEXT UNIQUE NOT NULL,
                response TEXT NOT NULL,
                sources TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.commit()
        conn.close()

    # ── Entity Operations ──────────────────────────────────────────────

    def add_entity(self, name: str, entity_type: str, url: str = "", raw_text: str = ""):
        """Add or update an entity in the database."""
        conn = self._get_connection()
        cursor = conn.cursor()
        try:
            cursor.execute("""
                INSERT INTO entities (name, type, url, raw_text, ingested_at, status)
                VALUES (?, ?, ?, ?, ?, 'ingested')
                ON CONFLICT(name) DO UPDATE SET
                    url = excluded.url,
                    raw_text = excluded.raw_text,
                    ingested_at = excluded.ingested_at,
                    status = 'ingested'
            """, (name, entity_type, url, raw_text, datetime.now().isoformat()))
            conn.commit()
        finally:
            conn.close()

    def is_entity_ingested(self, name: str) -> bool:
        """Check if an entity has already been ingested."""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT status FROM entities WHERE name = ? AND status = 'ingested'",
            (name,)
        )
        result = cursor.fetchone()
        conn.close()
        return result is not None

    def get_all_entities(self) -> list:
        """Get all ingested entities."""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT name, type, url, chunk_count, ingested_at FROM entities WHERE status = 'ingested'")
        rows = cursor.fetchall()
        conn.close()
        return [dict(row) for row in rows]

    def get_entity_count(self) -> dict:
        """Get count of entities by type."""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT type, COUNT(*) as count
            FROM entities WHERE status = 'ingested'
            GROUP BY type
        """)
        rows = cursor.fetchall()
        conn.close()
        return {row["type"]: row["count"] for row in rows}

    def update_chunk_count(self, name: str, count: int):
        """Update the chunk count for an entity."""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            "UPDATE entities SET chunk_count = ? WHERE name = ?",
            (count, name)
        )
        conn.commit()
        conn.close()

    def mark_failed(self, name: str, entity_type: str):
        """Mark an entity as failed during ingestion."""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO entities (name, type, status, ingested_at)
            VALUES (?, ?, 'failed', ?)
            ON CONFLICT(name) DO UPDATE SET status = 'failed'
        """, (name, entity_type, datetime.now().isoformat()))
        conn.commit()
        conn.close()

    # ── Chunk Operations ───────────────────────────────────────────────

    def add_chunks(self, entity_name: str, chunks: list):
        """Store chunk metadata in the database."""
        conn = self._get_connection()
        cursor = conn.cursor()
        for i, chunk in enumerate(chunks):
            cursor.execute("""
                INSERT INTO chunks (entity_name, chunk_index, chunk_text, char_start, char_end)
                VALUES (?, ?, ?, ?, ?)
            """, (entity_name, i, chunk["text"], chunk.get("start", 0), chunk.get("end", 0)))
        conn.commit()
        conn.close()

    def get_chunks_for_entity(self, entity_name: str) -> list:
        """Get all chunks for a specific entity."""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT chunk_index, chunk_text FROM chunks WHERE entity_name = ? ORDER BY chunk_index",
            (entity_name,)
        )
        rows = cursor.fetchall()
        conn.close()
        return [dict(row) for row in rows]

    # ── Cache Operations ───────────────────────────────────────────────

    def get_cached_response(self, query: str):
        """Get a cached response for a query."""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT response, sources FROM query_cache WHERE query = ?",
            (query.strip().lower(),)
        )
        result = cursor.fetchone()
        conn.close()
        if result:
            return {"response": result["response"], "sources": result["sources"]}
        return None

    def cache_response(self, query: str, response: str, sources: str = ""):
        """Cache a response for a query."""
        conn = self._get_connection()
        cursor = conn.cursor()
        try:
            cursor.execute("""
                INSERT INTO query_cache (query, response, sources)
                VALUES (?, ?, ?)
                ON CONFLICT(query) DO UPDATE SET
                    response = excluded.response,
                    sources = excluded.sources,
                    created_at = CURRENT_TIMESTAMP
            """, (query.strip().lower(), response, sources))
            conn.commit()
        finally:
            conn.close()

    # ── Reset Operations ───────────────────────────────────────────────

    def clear_all(self):
        """Clear all data from the database."""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM chunks")
        cursor.execute("DELETE FROM entities")
        cursor.execute("DELETE FROM query_cache")
        conn.commit()
        conn.close()

    def clear_cache(self):
        """Clear only the query cache."""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM query_cache")
        conn.commit()
        conn.close()
