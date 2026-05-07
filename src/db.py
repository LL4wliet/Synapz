from neo4j import GraphDatabase
import config

_driver = None
_ALLOWED_REL_TYPES = {"RELATES_TO", "CAUSES", "ANALOGY", "CONTRADICTS"}


def get_driver():
    global _driver
    if _driver is None:
        _driver = GraphDatabase.driver(
            config.NEO4J_URI,
            auth=(config.NEO4J_USERNAME, config.NEO4J_PASSWORD),
        )
    return _driver


def setup_constraints() -> None:
    with get_driver().session() as session:
        session.run(
            "CREATE CONSTRAINT idea_unique IF NOT EXISTS "
            "FOR (n:Idea) REQUIRE n.text IS UNIQUE"
        )


def create_node(
    text: str,
    node_type: str,
    confidence: float,
    source: str = "ai",
    validated_at: str | None = None,
    validator_version: str | None = None,
) -> None:
    with get_driver().session() as session:
        session.execute_write(
            _create_node_tx, text, node_type, confidence, source, validated_at, validator_version
        )


def _create_node_tx(tx, text, node_type, confidence, source, validated_at, validator_version):
    tx.run(
        "MERGE (n:Idea {text: $text}) "
        "ON CREATE SET n.type = $type, n.confidence = $confidence, "
        "n.source = $source, n.created_at = timestamp(), "
        "n.validated_at = $validated_at, n.validator_version = $validator_version, "
        "n.usage_count = 0, n.expansion_score = 0.0",
        text=text,
        type=node_type,
        confidence=confidence,
        source=source,
        validated_at=validated_at,
        validator_version=validator_version,
    )


def find_node(text: str) -> dict | None:
    with get_driver().session() as session:
        return session.execute_read(_find_node_tx, text)


def _find_node_tx(tx, text):
    result = tx.run("MATCH (n:Idea {text: $text}) RETURN n", text=text)
    record = result.single()
    return dict(record["n"]) if record else None


def create_relationship(
    text_a: str, text_b: str, rel_type: str, strength: float, source: str = "ai"
) -> None:
    if rel_type not in _ALLOWED_REL_TYPES:
        raise ValueError(f"Invalid relationship type: {rel_type}")
    with get_driver().session() as session:
        session.execute_write(_create_rel_tx, text_a, text_b, rel_type, strength, source)


def _create_rel_tx(tx, text_a, text_b, rel_type, strength, source):
    tx.run(
        f"MATCH (a:Idea {{text: $text_a}}), (b:Idea {{text: $text_b}}) "
        f"MERGE (a)-[r:{rel_type}]->(b) "
        f"ON CREATE SET r.strength = $strength, r.source = $source, r.created_at = timestamp()",
        text_a=text_a,
        text_b=text_b,
        strength=strength,
        source=source,
    )


def get_neighbors(text: str) -> list[dict]:
    with get_driver().session() as session:
        return session.execute_read(_get_neighbors_tx, text)


def _get_neighbors_tx(tx, text):
    result = tx.run(
        "MATCH (a:Idea {text: $text})-[r]->(b) "
        "RETURN b.text AS text, type(r) AS rel, r.strength AS strength",
        text=text,
    )
    return [{"text": r["text"], "rel": r["rel"], "strength": r["strength"]} for r in result]


def save_embedding(text: str, embedding: list[float]) -> None:
    if not isinstance(embedding, list):
        raise TypeError("embedding must be a list of floats")
    with get_driver().session() as session:
        session.execute_write(_save_embedding_tx, text, embedding)


def _save_embedding_tx(tx, text, embedding):
    tx.run(
        "MATCH (n:Idea {text: $text}) SET n.embedding = $embedding",
        text=text,
        embedding=embedding,
    )


def get_embedding(text: str) -> list[float] | None:
    with get_driver().session() as session:
        return session.execute_read(_get_embedding_tx, text)


def _get_embedding_tx(tx, text):
    result = tx.run(
        "MATCH (n:Idea {text: $text}) RETURN n.embedding AS embedding",
        text=text,
    )
    record = result.single()
    if record and record["embedding"] is not None:
        emb = record["embedding"]
        if not isinstance(emb, list):
            return None
        return emb
    return None


def increment_usage(text: str) -> int:
    with get_driver().session() as session:
        return session.execute_write(_increment_usage_tx, text)


def _increment_usage_tx(tx, text):
    result = tx.run(
        "MATCH (n:Idea {text: $text}) "
        "SET n.usage_count = coalesce(n.usage_count, 0) + 1 "
        "RETURN n.usage_count AS usage_count",
        text=text,
    )
    record = result.single()
    return int(record["usage_count"]) if record else 0


def get_connectivity(text: str) -> int:
    with get_driver().session() as session:
        return session.execute_read(_get_connectivity_tx, text)


def _get_connectivity_tx(tx, text):
    result = tx.run(
        "MATCH (n:Idea {text: $text})-[r]-() "
        "RETURN count(r) AS connectivity",
        text=text,
    )
    record = result.single()
    return int(record["connectivity"]) if record else 0


def update_expansion_score(text: str, score: float) -> None:
    with get_driver().session() as session:
        session.execute_write(_update_expansion_score_tx, text, score)


def _update_expansion_score_tx(tx, text, score):
    tx.run(
        "MATCH (n:Idea {text: $text}) SET n.expansion_score = $score",
        text=text,
        score=score,
    )


def get_top_nodes(limit: int) -> list[dict]:
    with get_driver().session() as session:
        return session.execute_read(_get_top_nodes_tx, limit)


def _get_top_nodes_tx(tx, limit):
    result = tx.run(
        "MATCH (n:Idea) "
        "RETURN n.text AS text, n.expansion_score AS expansion_score, "
        "n.usage_count AS usage_count, n.confidence AS confidence "
        "ORDER BY n.expansion_score DESC "
        "LIMIT $limit",
        limit=limit,
    )
    return [
        {
            "text": r["text"],
            "expansion_score": float(r["expansion_score"] or 0.0),
            "usage_count": int(r["usage_count"] or 0),
            "confidence": float(r["confidence"] or 0.0),
        }
        for r in result
    ]


def get_neighbor_confidences(text: str) -> list[float]:
    with get_driver().session() as session:
        return session.execute_read(_get_neighbor_confidences_tx, text)


def _get_neighbor_confidences_tx(tx, text):
    result = tx.run(
        "MATCH (n:Idea {text: $text})-[r]-(m) "
        "WITH DISTINCT m "
        "RETURN m.confidence AS confidence",
        text=text,
    )
    return [float(r["confidence"]) for r in result if r["confidence"] is not None]


def update_confidence(text: str, value: float) -> None:
    with get_driver().session() as session:
        session.execute_write(_update_confidence_tx, text, value)


def _update_confidence_tx(tx, text, value):
    tx.run(
        "MATCH (n:Idea {text: $text}) SET n.confidence = $value",
        text=text,
        value=value,
    )


def create_contradiction(text_a: str, text_b: str) -> None:
    with get_driver().session() as session:
        session.execute_write(_create_contradiction_tx, text_a, text_b)


def _create_contradiction_tx(tx, text_a, text_b):
    tx.run(
        "MATCH (a:Idea {text: $a}), (b:Idea {text: $b}) "
        "MERGE (a)-[:CONTRADICTS]->(b) "
        "MERGE (b)-[:CONTRADICTS]->(a)",
        a=text_a,
        b=text_b,
    )


def get_node_confidence(text: str) -> float:
    with get_driver().session() as session:
        result = session.execute_read(_get_node_confidence_tx, text)
        return result if result is not None else 0.0


def _get_node_confidence_tx(tx, text):
    result = tx.run(
        "MATCH (n:Idea {text: $text}) RETURN n.confidence AS confidence",
        text=text,
    )
    record = result.single()
    if record and record["confidence"] is not None:
        return float(record["confidence"])
    return 0.0


def get_reasoning_paths(seed: str, depth: int = 2) -> list[dict]:
    with get_driver().session() as session:
        return session.execute_read(_get_reasoning_paths_tx, seed)


def _get_reasoning_paths_tx(tx, seed):
    result = tx.run(
        "MATCH path = (a:Idea {text: $seed})-[r*1..2]-(b) "
        "WHERE b <> a "
        "RETURN nodes(path) AS nodes, relationships(path) AS rels "
        "ORDER BY length(path), b.expansion_score DESC, b.text "
        "LIMIT 20",
        seed=seed,
    )
    paths = []
    for record in result:
        nodes = record["nodes"]
        rels = record["rels"]
        paths.append({
            "nodes": [n["text"] for n in nodes],
            "relations": [r.type for r in rels],
            "node_confidences": [float(n["confidence"] or 0.0) for n in nodes],
            "node_expansion_scores": [float(n["expansion_score"] or 0.0) for n in nodes],
        })
    return paths
