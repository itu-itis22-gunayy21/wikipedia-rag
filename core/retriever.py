"""
Query Retriever
================

Analyzes user queries to determine whether they are about a person, place,
or both, then retrieves the most relevant chunks from the vector store.

Query Routing Strategy:
- Keyword-based: checks for person/place keywords in the query
- Entity name matching: checks if query contains any known entity names
- Country/location alias matching for common place questions
- Fallback: if unclear, searches both person and place types
"""

import re

import config
from core.embeddings import get_embedding
from core.vector_store import VectorStore


class Retriever:
    """Retrieves relevant chunks for a user query."""

    def __init__(self, vector_store: VectorStore = None):
        self.vector_store = vector_store or VectorStore()

        self.person_names = {name.lower(): name for name in config.PEOPLE}
        self.place_names = {name.lower(): name for name in config.PLACES}
        self.all_names = {**self.person_names, **self.place_names}

    def classify_query(self, query: str) -> dict:
        query_lower = query.lower().strip()

        matched_persons = []
        matched_places = []

        for name_lower, name in self.person_names.items():
            if name_lower in query_lower:
                matched_persons.append(name)
            else:
                parts = name.split()
                for part in parts:
                    if len(part) > 3 and part.lower() in query_lower:
                        matched_persons.append(name)
                        break

        for name_lower, name in self.place_names.items():
            if name_lower in query_lower:
                matched_places.append(name)
            else:
                parts = name.split()
                for part in parts:
                    if len(part) > 3 and part.lower() in query_lower:
                        matched_places.append(name)
                        break

        # Country / city aliases for general place questions
        country_place_aliases = {
            "turkey": ["Hagia Sophia"],
            "türkiye": ["Hagia Sophia"],
            "istanbul": ["Hagia Sophia"],
            "france": ["Eiffel Tower"],
            "paris": ["Eiffel Tower"],
            "china": ["Great Wall of China"],
            "india": ["Taj Mahal"],
            "egypt": ["Pyramids of Giza"],
            "nepal": ["Mount Everest"],
            "italy": ["Colosseum"],
            "rome": ["Colosseum"],
            "peru": ["Machu Picchu"],
            "united states": ["Statue of Liberty", "Grand Canyon"],
            "usa": ["Statue of Liberty", "Grand Canyon"],
            "america": ["Statue of Liberty", "Grand Canyon"],
        }

        for alias, places in country_place_aliases.items():
            if alias in query_lower:
                for place in places:
                    if place not in matched_places:
                        matched_places.append(place)

        person_score = 0
        place_score = 0

        for keyword in config.PERSON_KEYWORDS:
            if keyword in query_lower:
                person_score += 1

        for keyword in config.PLACE_KEYWORDS:
            if keyword in query_lower:
                place_score += 1

        matched_entities = matched_persons + matched_places

        if matched_persons and matched_places:
            query_type = "both"
        elif matched_persons:
            query_type = "person"
        elif matched_places:
            query_type = "place"
        elif person_score > place_score:
            query_type = "person"
        elif place_score > person_score:
            query_type = "place"
        else:
            query_type = "both"

        return {
            "type": query_type,
            "matched_entities": matched_entities,
            "matched_persons": matched_persons,
            "matched_places": matched_places,
            "person_score": person_score,
            "place_score": place_score,
        }

    def retrieve(self, query: str, top_k: int = None) -> dict:
        top_k = top_k or config.TOP_K

        classification = self.classify_query(query)
        query_embedding = get_embedding(query)

        chunks = []

        if classification["type"] == "both" and classification["matched_entities"]:
            for entity_name in classification["matched_entities"]:
                entity_chunks = self.vector_store.query(
                    query_embedding=query_embedding,
                    entity_names=[entity_name],
                    n_results=top_k,
                )
                chunks.extend(entity_chunks)

        elif classification["matched_entities"]:
            chunks = self.vector_store.query(
                query_embedding=query_embedding,
                entity_type=classification["type"] if classification["type"] != "both" else None,
                entity_names=classification["matched_entities"],
                n_results=top_k,
            )

        else:
            entity_type = classification["type"] if classification["type"] != "both" else None
            chunks = self.vector_store.query(
                query_embedding=query_embedding,
                entity_type=entity_type,
                n_results=top_k,
            )

        context = self._format_context(chunks)

        return {
            "chunks": chunks,
            "query_type": classification["type"],
            "matched_entities": classification["matched_entities"],
            "context": context,
        }

    def _format_context(self, chunks: list) -> str:
        if not chunks:
            return "No relevant information found in the database."

        context_parts = []
        seen_texts = set()

        for chunk in chunks:
            text_key = chunk["text"][:100]
            if text_key in seen_texts:
                continue
            seen_texts.add(text_key)

            source = chunk.get("entity_name", "Unknown")
            entity_type = chunk.get("entity_type", "unknown")
            context_parts.append(
                f"[Source: {source} ({entity_type})]\n{chunk['text']}"
            )

        return "\n\n---\n\n".join(context_parts)