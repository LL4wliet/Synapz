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


def create_node(text: str, node_type: str, confidence: float, source: str = "ai") -> None:
    with get_driver().session() as session:
        session.execute_write(_create_node_tx, text, node_type, confidence, source)


def _create_node_tx(tx, text, node_type, confidence, source):
    tx.run(
        "MERGE (n:Idea {text: $text}) "
        "ON CREATE SET n.type = $type, n.confidence = $confidence, "
        "n.source = $source, n.created_at = timestamp()",
        text=text,
        type=node_type,
        confidence=confidence,
        source=source,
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
