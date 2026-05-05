from db import create_node, create_relationship, get_neighbors
from ai import generate_related_concepts
import config


def process_input(text: str) -> list[dict]:
    text = text.strip()
    if not text or len(text) > 200:
        raise ValueError("Input must be 1–200 characters")

    create_node(text, "concept", 0.95, source="user")

    existing = get_neighbors(text)
    if len(existing) >= config.MAX_EDGES_PER_NODE:
        return [{"text": n["text"], "type": n["rel"], "strength": n["strength"]} for n in existing]

    concepts = generate_related_concepts(text)
    results = []

    for concept in concepts:
        concept_text = concept.get("text", "").strip()
        concept_type = concept.get("type", "concept")
        strength = float(concept.get("strength", 0.7))

        if not concept_text or len(concept_text) > 200:
            continue
        if strength < config.MIN_STRENGTH:
            continue
        if concept_text.lower() == text.lower():
            continue

        create_node(concept_text, concept_type, strength, source="ai")
        create_relationship(text, concept_text, "RELATES_TO", strength)
        results.append({"text": concept_text, "type": concept_type, "strength": strength})

    return results
