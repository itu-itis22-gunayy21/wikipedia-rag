"""
Wikipedia RAG — Streamlit Chat Interface
==========================================

A ChatGPT-style chat UI for asking questions about famous people and places.
Uses local LLM (Ollama) and local vector store (ChromaDB) for fully
offline operation.

Features:
- Chat-style message interface
- Streaming responses
- Source citations with expandable context
- Chat history memory
- Follow-up question support
- Latency measurement
- Response caching
- System status sidebar
- Clear/Reset functionality

Usage:
    streamlit run app.py
"""

import sys
import os
import time
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st

import config
from core.database import Database
from core.vector_store import VectorStore
from core.retriever import Retriever
from core.generator import generate_answer, test_llm_connection
from core.embeddings import test_embedding_connection


st.set_page_config(
    page_title="Wikipedia RAG Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #0f0f23 0%, #1a1a3e 50%, #0f0f23 100%);
    }

    .stChatMessage {
        border-radius: 12px !important;
        margin-bottom: 8px !important;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a3e 0%, #0f0f23 100%);
    }

    [data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 10px;
        padding: 12px;
    }

    .streamlit-expanderHeader {
        background: rgba(255, 255, 255, 0.05) !important;
        border-radius: 8px !important;
    }

    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.2em;
        font-weight: 700;
        margin-bottom: 0;
    }

    .sub-header {
        color: #a0a0c0;
        font-size: 1.0em;
        margin-top: -10px;
    }

    .latency-badge {
        display: inline-block;
        background: rgba(102, 126, 234, 0.2);
        color: #667eea;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 0.8em;
        margin-top: 4px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def init_database():
    return Database(config.SQLITE_DB)


@st.cache_resource
def init_vector_store():
    return VectorStore()


@st.cache_resource
def init_retriever():
    return Retriever(init_vector_store())


@st.cache_data(ttl=300)
def check_services_cached():
    """Cache Ollama health checks to reduce startup freezing."""
    return test_llm_connection(), test_embedding_connection()


@st.cache_data(ttl=300)
def get_dashboard_stats_cached():
    """Cache sidebar database/vector stats for faster page loading."""
    db_local = init_database()
    vs_local = init_vector_store()
    return db_local.get_entity_count(), vs_local.get_stats()


def get_recent_chat_context(max_turns=4):
    """
    Build short chat memory from recent messages.
    This helps the model understand follow-up questions.
    """
    if "messages" not in st.session_state:
        return ""

    recent_messages = st.session_state.messages[-max_turns * 2:]
    lines = []

    for msg in recent_messages:
        role = "User" if msg["role"] == "user" else "Assistant"
        content = msg["content"]
        lines.append(f"{role}: {content}")

    return "\n".join(lines)


def resolve_followup_query(prompt):
    """
    If the user asks a follow-up question like:
    - What about his theory?
    - Where was he born?
    - What is it known for?

    This function attaches recent chat context to improve retrieval.
    """
    followup_words = [
        "he", "she", "his", "her", "him",
        "it", "its", "they", "them", "their",
        "this", "that", "those", "these",
        "what about", "tell me more", "more about"
    ]

    prompt_lower = prompt.lower()
    is_followup = any(word in prompt_lower for word in followup_words)

    chat_context = get_recent_chat_context()

    if is_followup and chat_context:
        return (
            "Use the recent chat history to understand the user's follow-up question.\n\n"
            f"Recent chat history:\n{chat_context}\n\n"
            f"Current question: {prompt}"
        )

    return prompt


if "messages" not in st.session_state:
    st.session_state.messages = []

if "total_queries" not in st.session_state:
    st.session_state.total_queries = 0


with st.sidebar:
    st.markdown("## 📚 Wikipedia RAG")
    st.markdown("---")

    st.markdown("### System Status")

    llm_ok, emb_ok = check_services_cached()

    col1, col2 = st.columns(2)

    with col1:
        if llm_ok:
            st.markdown("🟢 **LLM**")
        else:
            st.markdown("🔴 **LLM**")

    with col2:
        if emb_ok:
            st.markdown("🟢 **Embeddings**")
        else:
            st.markdown("🔴 **Embeddings**")

    if not llm_ok or not emb_ok:
        st.warning(
            "⚠️ Ollama services are not fully available. "
            f"Make sure Ollama is running at {config.OLLAMA_BASE_URL}"
        )

    st.markdown("---")

    st.markdown("### 📊 Database Stats")

    db = init_database()
    entity_counts, vs_stats = get_dashboard_stats_cached()

    col1, col2 = st.columns(2)

    with col1:
        st.metric("People", entity_counts.get("person", 0))

    with col2:
        st.metric("Places", entity_counts.get("place", 0))

    st.metric("Total Chunks", vs_stats.get("total_chunks", 0))
    st.metric("Queries This Session", st.session_state.total_queries)

    st.markdown("---")

    st.markdown("### 🤖 Model Info")
    st.markdown(f"**LLM:** `{config.LLM_MODEL}`")
    st.markdown(f"**Embeddings:** `{config.EMBEDDING_MODEL}`")
    st.markdown(f"**Chunk Size:** {config.CHUNK_SIZE} chars")
    st.markdown(f"**Overlap:** {config.CHUNK_OVERLAP} chars")
    st.markdown(f"**Top-K:** {config.TOP_K} chunks")

    st.markdown("---")

    st.markdown("### 🧠 Memory")
    st.markdown("Chat history is stored during the current session.")
    st.markdown("Follow-up questions can use recent conversation context.")

    st.markdown("---")

    st.markdown("### ⚙️ Actions")

    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.session_state.total_queries = 0
        st.rerun()

    if st.button("🔄 Clear Response Cache", use_container_width=True):
        db.clear_cache()
        st.cache_data.clear()
        st.success("Cache cleared!")

    st.markdown("---")

    st.markdown("### 💡 Example Queries")

    example_queries = [
        "Who was Albert Einstein?",
        "What about his theory?",
        "Where is the Eiffel Tower?",
        "Compare Messi and Ronaldo",
        "Which place is in Turkey?",
        "Who is the president of Mars?",
    ]

    for eq in example_queries:
        if st.button(eq, key=f"ex_{eq}", use_container_width=True):
            st.session_state.messages.append({"role": "user", "content": eq})
            st.rerun()


st.markdown(
    '<p class="main-header">📚 Wikipedia RAG Assistant</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="sub-header">Ask me about famous people and places — powered by local AI</p>',
    unsafe_allow_html=True
)

st.markdown("")


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant" and "sources" in message:
            sources = message["sources"]

            if sources:
                with st.expander(f"📎 View Sources ({len(sources)} chunks)"):
                    for i, source in enumerate(sources):
                        entity = source.get("entity_name", "Unknown")
                        entity_type = source.get("entity_type", "")
                        distance = source.get("distance", 0)

                        try:
                            similarity = 1 - float(distance)
                        except Exception:
                            similarity = 0

                        st.markdown(
                            f"**{i + 1}. {entity}** ({entity_type}) — similarity: {similarity:.2f}"
                        )

                        st.markdown(f"> {source.get('text', '')[:300]}...")

                        if source.get("source_url"):
                            st.markdown(f"[Wikipedia Link]({source['source_url']})")

                        st.markdown("---")

        if message["role"] == "assistant" and "latency" in message:
            st.markdown(
                f'<span class="latency-badge">⏱️ {message["latency"]:.2f}s</span>',
                unsafe_allow_html=True
            )


if prompt := st.chat_input("Ask about a famous person or place..."):
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        start_time = time.time()

        memory_enhanced_prompt = resolve_followup_query(prompt)

        cached = db.get_cached_response(memory_enhanced_prompt)

        if cached:
            st.markdown(cached["response"])

            elapsed = time.time() - start_time
            sources_data = json.loads(cached["sources"]) if cached["sources"] else []

            st.markdown(
                f'<span class="latency-badge">⏱️ {elapsed:.2f}s (cached)</span>',
                unsafe_allow_html=True
            )

            st.session_state.messages.append({
                "role": "assistant",
                "content": cached["response"],
                "sources": sources_data,
                "latency": elapsed,
            })

        else:
            retriever = init_retriever()

            retrieval_start = time.time()
            retrieval_result = retriever.retrieve(memory_enhanced_prompt)
            retrieval_time = time.time() - retrieval_start

            context = retrieval_result["context"]
            chunks = retrieval_result["chunks"]

            chat_context = get_recent_chat_context()

            if chat_context:
                final_context = (
                    "Recent chat history:\n"
                    f"{chat_context}\n\n"
                    "Retrieved Wikipedia context:\n"
                    f"{context}"
                )
            else:
                final_context = context

            generation_start = time.time()
            response_placeholder = st.empty()
            full_response = ""

            try:
                for token in generate_answer(prompt, final_context, stream=True):
                    full_response += token
                    response_placeholder.markdown(full_response + "▌")

                response_placeholder.markdown(full_response)

            except Exception as e:
                full_response = f"Error generating response: {e}"
                response_placeholder.markdown(full_response)

            generation_time = time.time() - generation_start
            total_time = time.time() - start_time

            if chunks:
                with st.expander(f"📎 View Sources ({len(chunks)} chunks)"):
                    for i, source in enumerate(chunks):
                        entity = source.get("entity_name", "Unknown")
                        entity_type = source.get("entity_type", "")
                        distance = source.get("distance", 0)

                        try:
                            similarity = 1 - float(distance)
                        except Exception:
                            similarity = 0

                        st.markdown(
                            f"**{i + 1}. {entity}** ({entity_type}) — similarity: {similarity:.2f}"
                        )

                        st.markdown(f"> {source.get('text', '')[:300]}...")

                        if source.get("source_url"):
                            st.markdown(f"[Wikipedia Link]({source['source_url']})")

                        st.markdown("---")

            st.markdown(
                f'<span class="latency-badge">⏱️ Total: {total_time:.2f}s '
                f'(Retrieval: {retrieval_time:.2f}s | Generation: {generation_time:.2f}s)</span>',
                unsafe_allow_html=True
            )

            sources_json = json.dumps([
                {
                    "entity_name": c.get("entity_name", ""),
                    "entity_type": c.get("entity_type", ""),
                    "text": c.get("text", "")[:200],
                    "source_url": c.get("source_url", ""),
                    "distance": c.get("distance", 0),
                }
                for c in chunks
            ])

            db.cache_response(memory_enhanced_prompt, full_response, sources_json)

            st.session_state.messages.append({
                "role": "assistant",
                "content": full_response,
                "sources": chunks,
                "latency": total_time,
            })

        st.session_state.total_queries += 1