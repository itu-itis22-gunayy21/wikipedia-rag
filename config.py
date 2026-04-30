"""
Configuration for the Wikipedia RAG System
============================================

Central configuration file containing all constants,
entity lists, model settings, and query routing keywords.
"""

import os

# ── Paths ──────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CHROMA_DIR = os.path.join(DATA_DIR, "chroma")
SQLITE_DB = os.path.join(DATA_DIR, "wikipedia.db")

# ── Ollama Settings ────────────────────────────────────────────────────
OLLAMA_BASE_URL = "http://localhost:11434"
LLM_MODEL = "llama3.2:3b"
EMBEDDING_MODEL = "nomic-embed-text"

# ── Chunking Settings ─────────────────────────────────────────────────
CHUNK_SIZE = 500          # characters per chunk
CHUNK_OVERLAP = 100       # overlap between consecutive chunks

# ── Retrieval Settings ─────────────────────────────────────────────────
TOP_K = 5                 # number of chunks to retrieve per query
SIMILARITY_THRESHOLD = 0.3  # minimum similarity to include a chunk

# ── ChromaDB Settings ─────────────────────────────────────────────────
COLLECTION_NAME = "wikipedia_chunks"

# ── Entity Lists ───────────────────────────────────────────────────────
# Minimum required: 20 people + 20 places

PEOPLE = [
    "Albert Einstein",
    "Marie Curie",
    "Leonardo da Vinci",
    "William Shakespeare",
    "Ada Lovelace",
    "Nikola Tesla",
    "Lionel Messi",
    "Cristiano Ronaldo",
    "Taylor Swift",
    "Frida Kahlo",
    "Isaac Newton",
    "Cleopatra",
    "Mahatma Gandhi",
    "Nelson Mandela",
    "Wolfgang Amadeus Mozart",
    "Charles Darwin",
    "Napoleon Bonaparte",
    "Martin Luther King Jr.",
    "Pablo Picasso",
    "Stephen Hawking",
]

PLACES = [
    "Eiffel Tower",
    "Great Wall of China",
    "Taj Mahal",
    "Grand Canyon",
    "Machu Picchu",
    "Colosseum",
    "Hagia Sophia",
    "Statue of Liberty",
    "Pyramids of Giza",
    "Mount Everest",
    "Stonehenge",
    "Petra",
    "Angkor Wat",
    "Great Barrier Reef",
    "Niagara Falls",
    "Santorini",
    "Mount Fuji",
    "Galápagos Islands",
    "Amazon rainforest",
    "Victoria Falls",
]

# ── Query Routing Keywords ─────────────────────────────────────────────
# Used by the retriever to determine if a query is about a person, place, or both.

PERSON_KEYWORDS = [
    "who", "born", "died", "discovered", "invented", "created",
    "wrote", "composed", "painted", "scientist", "artist", "player",
    "singer", "musician", "author", "philosopher", "president",
    "leader", "person", "famous for", "known for", "career",
    "life", "biography", "achievement", "award", "nobel",
]

PLACE_KEYWORDS = [
    "where", "located", "built", "tower", "mountain", "canyon",
    "wall", "temple", "monument", "statue", "pyramid", "island",
    "river", "falls", "reef", "city", "country", "continent",
    "landmark", "architecture", "height", "visit", "tourist",
    "ancient", "ruins", "wonder", "ocean", "sea", "lake",
]

# ── System Prompt for LLM ─────────────────────────────────────────────
SYSTEM_PROMPT = """You are a knowledgeable assistant that answers questions about famous people and places.

RULES:
1. Answer ONLY based on the provided context below. Do NOT use your own knowledge.
2. If the context does not contain enough information to answer the question, say "I don't have enough information in my database to answer that question."
3. Be concise but informative.
4. When comparing two entities, structure your answer with clear sections for each.
5. Always stay factual and grounded in the provided context.
6. If asked about someone or something not in the context, say "I don't have information about that in my database."
"""
