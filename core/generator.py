"""
LLM Answer Generator
=====================

Generates answers using a local language model via Ollama.
The generator takes a user query and retrieved context, then
produces a grounded answer.

Features:
- Context-grounded generation (avoids hallucination)
- Streaming support for real-time response display
- "I don't know" responses for insufficient context
- Source citation in responses

No external LLM API is used — fully local via Ollama.
"""

import json
import urllib.request
import urllib.error

import config


def generate_answer(query: str, context: str, stream: bool = False):
    """
    Generate an answer using the local LLM.

    Args:
        query: The user's question.
        context: Retrieved context from the vector store.
        stream: If True, yields tokens as they are generated.

    Returns:
        If stream=False: The complete answer string.
        If stream=True: A generator yielding token strings.
    """
    # Build the prompt
    prompt = _build_prompt(query, context)

    if stream:
        return _generate_stream(prompt)
    else:
        return _generate_complete(prompt)


def _build_prompt(query: str, context: str) -> str:
    """Build the full prompt with system instructions, context, and query."""
    return f"""{config.SYSTEM_PROMPT}

CONTEXT (from Wikipedia database):
{context}

USER QUESTION: {query}

ANSWER:"""


def _generate_complete(prompt: str) -> str:
    """Generate a complete (non-streaming) response."""
    url = f"{config.OLLAMA_BASE_URL}/api/generate"
    payload = json.dumps({
        "model": config.LLM_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.3,      # Low temperature for factual answers
            "top_p": 0.9,
            "num_predict": 1024,      # Max tokens to generate
        }
    }).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:
        with urllib.request.urlopen(req, timeout=120) as response:
            result = json.loads(response.read().decode("utf-8"))
            return result.get("response", "I encountered an error generating a response.")
    except urllib.error.URLError as e:
        return f"Error: Could not connect to Ollama at {config.OLLAMA_BASE_URL}. Is it running? ({e})"


def _generate_stream(prompt: str):
    """Generate a streaming response, yielding tokens as they arrive."""
    url = f"{config.OLLAMA_BASE_URL}/api/generate"
    payload = json.dumps({
        "model": config.LLM_MODEL,
        "prompt": prompt,
        "stream": True,
        "options": {
            "temperature": 0.3,
            "top_p": 0.9,
            "num_predict": 1024,
        }
    }).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:
        with urllib.request.urlopen(req, timeout=120) as response:
            # Read the streaming response line by line
            buffer = b""
            while True:
                byte = response.read(1)
                if not byte:
                    break
                buffer += byte
                if byte == b"\n":
                    line = buffer.decode("utf-8").strip()
                    buffer = b""
                    if line:
                        try:
                            data = json.loads(line)
                            token = data.get("response", "")
                            if token:
                                yield token
                            if data.get("done", False):
                                return
                        except json.JSONDecodeError:
                            continue
    except urllib.error.URLError as e:
        yield f"Error: Could not connect to Ollama. ({e})"


def test_llm_connection() -> bool:
    """
    Test if the LLM model is available and responding.

    Returns:
        True if the LLM is working, False otherwise.
    """
    try:
        result = _generate_complete("Say 'hello' in one word.")
        return isinstance(result, str) and len(result) > 0 and "Error" not in result
    except Exception:
        return False
