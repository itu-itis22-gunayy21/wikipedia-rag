# Wikipedia RAG Assistant

A ChatGPT-style question answering system about famous people and places, powered entirely by local resources. No external LLM APIs are used.

Demo Video: Included in submission (ZIP file)

GitHub Repository: https://github.com/itu-itis22-gunayy21/wikipedia-rag

---

## Overview

This system ingests Wikipedia articles about 20+ famous people and 20+ famous places, processes them into searchable chunks, and uses a local language model to answer questions based on the retrieved context. It is a simplified **Retrieval Augmented Generation (RAG)** system running fully on localhost.

### Key Features

- 🧠 **Local LLM** — Uses Ollama with llama3.2:3b (no external API)
- 📐 **Local Embeddings** — Uses nomic-embed-text via Ollama
- 🗄️ **Vector Database** — ChromaDB with persistent storage
- 💾 **SQLite** — Metadata storage and response caching
- 🔍 **Smart Retrieval** — Keyword + entity name routing for person/place queries
- 💬 **Streaming Chat UI** — Streamlit-based ChatGPT-style interface
- 📎 **Source Citations** — View retrieved context chunks per answer
- ⏱️ **Latency Measurement** — Track retrieval and generation time
- 🔄 **Response Caching** — Cached answers for repeated queries
- ✨ **"I don't know"** — Explicitly returns "I don't know" when information is not found in the retrieved context
  🧠 Chat Memory — Supports follow-up questions using recent conversation context 
---

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                    Streamlit Chat UI                          │
│  ┌──────────┐  ┌────────────┐  ┌───────────┐  ┌──────────┐ │
│  │User Input │→│  Retriever  │→│ Generator  │→│ Response  │ │
│  └──────────┘  └─────┬──────┘  └─────┬─────┘  └──────────┘ │
│                      │               │                       │
│              ┌───────▼───────┐ ┌─────▼──────┐               │
│              │   ChromaDB    │ │   Ollama    │               │
│              │ (Vector Store)│ │ (Local LLM) │               │
│              └───────────────┘ └────────────┘               │
│              ┌───────────────┐                               │
│              │    SQLite     │                               │
│              │  (Metadata)   │                               │
│              └───────────────┘                               │
└──────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
wikipedia-rag/
├── app.py                     # Streamlit chat UI (main entry)
├── ingest.py                  # Wikipedia data ingestion script
├── config.py                  # Central configuration
├── core/
│   ├── __init__.py
│   ├── wikipedia_client.py    # Fetches Wikipedia pages via API
│   ├── chunker.py             # Document chunking logic
│   ├── embeddings.py          # Local embedding via Ollama
│   ├── vector_store.py        # ChromaDB wrapper
│   ├── retriever.py           # Query routing + retrieval
│   ├── generator.py           # LLM answer generation via Ollama
│   └── database.py            # SQLite metadata storage
├── data/                      # Generated data (gitignored)
│   ├── wikipedia.db           # SQLite database
│   └── chroma/                # ChromaDB persistent storage
├── requirements.txt
├── README.md
├── product_prd.md
└── recommendation.md
```

---

## Prerequisites

- **Python 3.8+**
- **Ollama** (local LLM runtime)

---

## Installation & Setup

### 1. Install Ollama

Download and install Ollama from: https://ollama.com/download

After installation, make sure Ollama is running:
```bash
ollama serve
```

### 2. Pull Required Models

```bash
# Language Model (for answer generation)
ollama pull llama3.2:3b

# Embedding Model (for vector embeddings)
ollama pull nomic-embed-text
```

### 3. Clone the Repository

```bash
git clone https://github.com/itu-itis22-gunayy21/wikipedia-rag.git
cd wikipedia-rag
```

### 4. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 5. Ingest Wikipedia Data

```bash
python ingest.py
```

This will:
- Fetch Wikipedia pages for 20 people and 20 places
- Split documents into chunks (500 chars with 100 char overlap)
- Generate local embeddings using nomic-embed-text
- Store everything in ChromaDB and SQLite

The ingestion process takes approximately 5–10 minutes depending on your hardware.

To force re-ingestion of all entities:
```bash
python ingest.py --force
```

### 6. Start the Application

```bash
streamlit run app.py
```

The app will open in your browser at: **http://localhost:8501**

---

## How It Works

### 1. Ingest Phase
Wikipedia articles are fetched via Wikipedia's Action API (plaintext extraction). Each article is split into fixed-size chunks (500 characters) with 100-character overlap. Chunks are embedded locally using Ollama's nomic-embed-text model and stored in a ChromaDB vector database with metadata (entity name, type, URL).

### 2. Query Routing
When a user asks a question, the system classifies it as being about a **person**, **place**, or **both** using:
- **Entity name matching**: Checks if the query contains known entity names (e.g., "Einstein" → person)
- **Keyword analysis**: Counts person-related keywords ("who", "born", "discovered") vs place-related keywords ("where", "located", "tower")
- This determines which metadata filter to apply during retrieval

### 3. Retrieval
The user's query is embedded using the same embedding model, and the top-K most similar chunks are retrieved from ChromaDB. Metadata filtering ensures only relevant entity types are searched. For comparison queries, chunks from each mentioned entity are retrieved separately.

### 4. Generation
The retrieved context and user query are passed to the local LLM (llama3.2:3b via Ollama). The system prompt instructs the model to:
- Answer only from provided context
- Say "I don't know" if context is insufficient
- Stay factual and avoid hallucination

Responses are streamed token-by-token for a real-time chat experience.

---

## Design Decisions

### Vector Store: Option B (Single collection with metadata)
I chose a single ChromaDB collection with a `type` metadata field (`person`/`place`) instead of two separate collections because:
- **Simpler architecture** — one collection, one query interface
- **Better for mixed queries** — "Which famous place is in Turkey?" can search both types
- **More scalable** — adding new entity types (events, inventions) requires no structural changes
- **Metadata filtering** achieves the same routing as separate stores

### Chunking: Fixed-size with overlap
- **500 characters** per chunk balances detail and context window usage
- **100 characters** overlap prevents information loss at chunk boundaries
- Sentence-boundary-aware splitting improves chunk coherence

### Model Choices
- **llama3.2:3b** — smallest Llama model, fast inference, good quality for RAG where context is provided
- **nomic-embed-text** — high-quality embeddings, runs efficiently via Ollama, 768-dimensional vectors

### Query Routing: Keyword + Entity Name
- Simple, transparent, and debuggable
- No additional ML model needed for classification
- Works well for the structured domain (people + places)

---

## Example Queries

### People
```
Who was Albert Einstein and what is he known for
What did Marie Curie discover
Why is Nikola Tesla famous
Compare Lionel Messi and Cristiano Ronaldo
What is Frida Kahlo known for
```

### Places
```
Where is the Eiffel Tower located
Why is the Great Wall of China important
What is Machu Picchu
What was the Colosseum used for
Where is Mount Everest
```

### Mixed
```
Which famous place is located in Turkey
Which person is associated with electricity
Compare Albert Einstein and Nikola Tesla
Compare the Eiffel Tower and the Statue of Liberty
```

### Failure Cases (should return "I don't know")
```
Who is the president of Mars
Tell me about a random unknown person John Doe
```

---

## Bonus Features Implemented

| Feature | Description |
|---------|-------------|
| ✅ Streaming responses | Token-by-token streaming via Ollama's streaming API |
| ✅ Citations / source highlighting | Expandable source panel showing retrieved chunks |
| ✅ Chat history memory | Full conversation history maintained in session |
| ✅ Latency measurement | Retrieval time + generation time displayed per response |
| ✅ Caching responses | SQLite-backed cache for repeated queries |
| ✅ Comparison questions | Entity-aware retrieval for multi-entity queries |
| ✅ "I don't know" for unknown entities | Prompt engineering for context-grounded answers |

---

## Tradeoffs & Limitations

1. **Embedding speed**: Single-threaded embedding via Ollama (~0.5s per chunk) means ingestion takes time for large datasets
2. **Chunk size**: Fixed 500-char chunks may split mid-sentence occasionally despite sentence-boundary heuristics
3. **Query routing**: Keyword-based classification can misroute ambiguous queries (e.g., "Who built the Eiffel Tower?" involves both a person and a place)
4. **Model limitations**: llama3.2:3b is a small model — complex reasoning or nuanced comparisons may be less accurate than larger models
5. **Context window**: Top-5 chunks may not always capture all relevant information for broad questions
6. **No real-time updates**: Data is static after ingestion; Wikipedia changes are not reflected

---

## Possible Improvements

- Use a larger model (e.g., Mistral 7B or Llama 3.2 8B) for better generation quality
- Implement semantic chunking (split by sections/paragraphs) instead of fixed-size
- Add re-ranking after initial retrieval for better precision
- Implement periodic re-ingestion for data freshness
- Add support for more entity types (events, inventions, companies)
- Use a more sophisticated query router (e.g., small classifier model)
- Add multi-turn conversation context (pass previous Q&A as context)

---

## License

MIT License
