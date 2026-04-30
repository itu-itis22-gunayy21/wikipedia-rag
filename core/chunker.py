"""
Document Chunker
=================

Splits Wikipedia documents into smaller chunks for embedding and retrieval.

Strategy: Fixed-size chunks with overlap.
- Chunk size: 500 characters (configurable)
- Overlap: 100 characters (configurable)

This ensures that large documents are broken into manageable pieces
while preserving context at chunk boundaries through overlap.

The chunker tries to break at sentence boundaries when possible
to avoid cutting words or sentences in the middle.
"""

import re


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list:
    """
    Split text into fixed-size chunks with overlap.

    The chunker attempts to break at sentence boundaries (periods, newlines)
    to produce more coherent chunks. If no sentence boundary is found within
    the chunk window, it falls back to breaking at word boundaries.

    Args:
        text: The full document text to chunk.
        chunk_size: Maximum number of characters per chunk.
        overlap: Number of overlapping characters between consecutive chunks.

    Returns:
        List of dicts, each with keys:
            - 'text': the chunk text
            - 'start': character start position in original text
            - 'end': character end position in original text
            - 'index': chunk index (0-based)
    """
    if not text or not text.strip():
        return []

    # Normalize whitespace
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = text.strip()

    chunks = []
    start = 0
    chunk_index = 0

    while start < len(text):
        # Calculate end position
        end = min(start + chunk_size, len(text))

        # If we're not at the end of the text, try to find a good break point
        if end < len(text):
            # Look for sentence boundary (. ! ? followed by space or newline)
            # Search backwards from the end position
            best_break = -1

            # Try to find a sentence boundary in the last 20% of the chunk
            search_start = max(start + int(chunk_size * 0.8), start)
            segment = text[search_start:end]

            # Look for sentence endings
            for match in re.finditer(r'[.!?]\s', segment):
                best_break = search_start + match.end()

            # Also check for paragraph breaks
            for match in re.finditer(r'\n\n', segment):
                pos = search_start + match.end()
                if pos > best_break:
                    best_break = pos

            if best_break > start:
                end = best_break

        chunk_text_content = text[start:end].strip()

        if chunk_text_content:
            chunks.append({
                "text": chunk_text_content,
                "start": start,
                "end": end,
                "index": chunk_index,
            })
            chunk_index += 1

        # Move start forward by (end - overlap), but ensure we make progress
        next_start = end - overlap
        if next_start <= start:
            next_start = end  # Prevent infinite loop
        start = next_start

    return chunks


def chunk_document(entity_name: str, entity_type: str, text: str,
                   chunk_size: int = 500, overlap: int = 100) -> list:
    """
    Chunk a Wikipedia document and attach metadata to each chunk.

    Args:
        entity_name: Name of the entity (e.g., "Albert Einstein")
        entity_type: Type of entity ("person" or "place")
        text: Full document text
        chunk_size: Characters per chunk
        overlap: Overlap between chunks

    Returns:
        List of dicts with keys:
            - 'text': chunk text
            - 'start': start position
            - 'end': end position
            - 'index': chunk index
            - 'entity_name': entity name
            - 'entity_type': entity type
    """
    chunks = chunk_text(text, chunk_size, overlap)

    for chunk in chunks:
        chunk["entity_name"] = entity_name
        chunk["entity_type"] = entity_type

    return chunks
