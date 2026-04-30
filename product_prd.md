# Product Requirements Document (PRD)
## Wikipedia RAG Assistant — Local Question Answering System (Project 3)

---

## 1. Overview

This project implements a **Retrieval Augmented Generation (RAG)** system that answers questions about famous people and places using only local resources. It combines the indexing and retrieval concepts from Project 1 with the AI-driven workflows from Project 2 to build a complete AI application.

The system ingests data from Wikipedia, processes it into searchable chunks, stores embeddings in a local vector database, and uses a local language model to generate grounded answers.

## 2. Problem Statement

Build a ChatGPT-like system that can:
- Answer questions about 20+ famous people and 20+ famous places
- Run entirely on localhost (no external API calls)
- Retrieve relevant information from a local knowledge base
- Generate context-grounded answers using a local LLM
- Handle unknown entities gracefully ("I don't know")
- Provide a chat-style user interface

## 3. Goals

| Goal | Priority | Success Metric |
|------|----------|----------------|
| Ingest 20+ people and 20+ places from Wikipedia | P0 | All 40 entities stored in vector DB |
| Chunk documents with configurable size and overlap | P0 | 500-char chunks with 100-char overlap |
| Generate and store embeddings locally | P0 | nomic-embed-text via Ollama |
| Retrieve relevant chunks based on query classification | P0 | Correct person/place/both routing |
| Generate grounded answers using local LLM | P0 | llama3.2:3b via Ollama |
| Chat-style UI with streaming | P0 | Streamlit with real-time token output |
| Handle unknown entities ("I don't know") | P0 | Context-grounded prompt engineering |
| Source citation display | P1 | Expandable source chunks per answer |
| Response caching | P1 | SQLite-backed query cache |
| Latency measurement | P1 | Retrieval + generation time per query |
| Comparison questions (cross-entity) | P1 | Multi-entity retrieval |

## 4. Technical Architecture

### 4.1 Technology Stack
- **Language:** Python 3.8+
- **Local LLM Runtime:** Ollama
- **LLM Model:** llama3.2:3b
- **Embedding Model:** nomic-embed-text (via Ollama)
- **Vector Store:** ChromaDB (persistent, cosine similarity)
- **Database:** SQLite (entity metadata, chunk storage, response cache)
- **UI:** Streamlit (chat-style interface)
- **HTTP Client:** Python's built-in `urllib` (no requests for core functionality)

### 4.2 Core Components

#### Wikipedia Client (`core/wikipedia_client.py`)
- Fetches Wikipedia page content via the Action API (plaintext extraction)
- Falls back to REST API with HTML stripping
- Uses Python's native `urllib` module
- Handles redirects and missing pages

#### Document Chunker (`core/chunker.py`)
- Fixed-size chunking (500 characters, configurable)
- 100-character overlap between consecutive chunks
- Sentence-boundary-aware splitting when possible
- Tags each chunk with entity metadata

#### Embedding Engine (`core/embeddings.py`)
- Generates embeddings locally via Ollama's `/api/embeddings` endpoint
- Uses nomic-embed-text model (768-dimensional vectors)
- No external API — fully local
- Connection testing utility

#### Vector Store (`core/vector_store.py`)
- ChromaDB with persistent storage
- Single collection with metadata filtering (Option B)
- Cosine similarity metric
- Metadata: entity_name, entity_type, chunk_index, source_url
- Supports entity-specific and type-specific queries

#### Query Retriever (`core/retriever.py`)
- Classifies queries as person/place/both using:
  - Entity name matching
  - Keyword frequency analysis
- Retrieves top-K chunks with appropriate metadata filter
- Formats context for LLM consumption
- Handles comparison queries with multi-entity retrieval

#### Answer Generator (`core/generator.py`)
- Builds context-grounded prompts with system instructions
- Calls Ollama's `/api/generate` endpoint
- Streaming support (token-by-token generation)
- Low temperature (0.3) for factual accuracy
- "I don't know" behavior via prompt engineering

### 4.3 Data Flow

```
User Query → Query Classification → Embedding → Vector Search → Context Assembly → LLM Generation → Streamed Response
```

### 4.4 Storage Design

**SQLite Database** (`data/wikipedia.db`):
- `entities` table: name, type, url, raw_text, chunk_count, status
- `chunks` table: entity_name, chunk_index, chunk_text, positions
- `query_cache` table: query, response, sources, timestamp

**ChromaDB** (`data/chroma/`):
- Collection: `wikipedia_chunks`
- Documents: chunk text
- Embeddings: 768-dimensional vectors
- Metadata: entity_name, entity_type, chunk_index, source_url

## 5. Constraints

- Must run entirely on localhost
- No external LLM API (OpenAI, Claude, etc.)
- Wikipedia content is fetched once during ingestion, not at query time
- Designed for single-machine execution
- Uses language-native functionality where possible (urllib instead of requests for API calls)

## 6. Entities

### People (20)
Albert Einstein, Marie Curie, Leonardo da Vinci, William Shakespeare, Ada Lovelace, Nikola Tesla, Lionel Messi, Cristiano Ronaldo, Taylor Swift, Frida Kahlo, Isaac Newton, Cleopatra, Mahatma Gandhi, Nelson Mandela, Wolfgang Amadeus Mozart, Charles Darwin, Napoleon Bonaparte, Martin Luther King Jr., Pablo Picasso, Stephen Hawking

### Places (20)
Eiffel Tower, Great Wall of China, Taj Mahal, Grand Canyon, Machu Picchu, Colosseum, Hagia Sophia, Statue of Liberty, Pyramids of Giza, Mount Everest, Stonehenge, Petra, Angkor Wat, Great Barrier Reef, Niagara Falls, Santorini, Mount Fuji, Galápagos Islands, Amazon rainforest, Victoria Falls

## 7. Success Criteria

1. All 40 entities are ingested and searchable
2. Relevant chunks are retrieved for each query type
3. LLM generates grounded, accurate answers
4. System correctly returns "I don't know" for unknown entities
5. Chat UI is responsive with streaming output
6. Source citations are visible and accurate
7. System runs fully offline after initial Wikipedia ingestion
