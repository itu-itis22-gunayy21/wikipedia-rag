"""
Local Embeddings via Ollama
============================

Generates text embeddings using Ollama's local embedding model (nomic-embed-text).
No external API is used — everything runs locally on the machine.

The embedding model converts text into numerical vectors that capture
semantic meaning, enabling similarity-based retrieval.
"""

import json
import urllib.request
import urllib.error

import config


def get_embedding(text: str, model: str = None, base_url: str = None) -> list:
    """
    Generate an embedding vector for the given text using Ollama.

    Args:
        text: The text to embed.
        model: The embedding model name (default: from config).
        base_url: Ollama API base URL (default: from config).

    Returns:
        A list of floats representing the embedding vector.

    Raises:
        Exception if the Ollama API call fails.
    """
    model = model or config.EMBEDDING_MODEL
    base_url = base_url or config.OLLAMA_BASE_URL

    url = f"{base_url}/api/embeddings"
    payload = json.dumps({
        "model": model,
        "prompt": text,
    }).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:
        with urllib.request.urlopen(req, timeout=60) as response:
            result = json.loads(response.read().decode("utf-8"))
            return result.get("embedding", [])
    except urllib.error.URLError as e:
        raise Exception(
            f"Failed to get embedding from Ollama. "
            f"Is Ollama running at {base_url}? Error: {e}"
        )


def get_embeddings_batch(texts: list, model: str = None, base_url: str = None) -> list:
    """
    Generate embeddings for a batch of texts.

    Processes texts one at a time through the Ollama API.
    (Ollama does not currently support batch embedding in a single call.)

    Args:
        texts: List of text strings to embed.
        model: The embedding model name.
        base_url: Ollama API base URL.

    Returns:
        List of embedding vectors (list of lists of floats).
    """
    embeddings = []
    for text in texts:
        emb = get_embedding(text, model=model, base_url=base_url)
        embeddings.append(emb)
    return embeddings


def test_embedding_connection() -> bool:
    """
    Test if the embedding model is available and responding.

    Returns:
        True if the embedding model is working, False otherwise.
    """
    try:
        result = get_embedding("test")
        return isinstance(result, list) and len(result) > 0
    except Exception:
        return False
