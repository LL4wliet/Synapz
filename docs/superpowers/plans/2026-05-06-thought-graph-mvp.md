# Thought Graph MVP Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** CLI tool where user types an idea → AI generates 3 related concepts → all stored as nodes+edges in Neo4j AuraDB.

**Architecture:** Four focused modules — `db.py` owns Neo4j operations, `ai.py` owns OpenAI calls, `service.py` orchestrates the pipeline, `main.py` is the CLI. No cross-module imports except `service.py` importing from `db` and `ai`.

**Tech Stack:** Python 3.10+, `neo4j` driver, `openai` SDK, `python-dotenv`, `pytest`, `pytest-mock`

---

## File Map

| File | Responsibility |
|------|----------------|
| `src/config.py` | Load `.env` vars; define constants (`MAX_RELATED=3`, `MIN_STRENGTH=0.6`, `MAX_EDGES_PER_NODE=5`) |
| `src/db.py` | Neo4j AuraDB: `get_driver()`, `setup_constraints()`, `create_node()`, `find_node()`, `create_relationship()`, `get_neighbors()` |
| `src/ai.py` | OpenAI: `get_client()`, `generate_related_concepts(text)` → `list[dict]` |
| `src/service.py` | Pipeline: `process_input(text)` — validates, calls ai, calls db, returns results |
| `src/main.py` | CLI loop: reads input → calls `process_input` → prints neighbors |
| `requirements.txt` | Dependencies |
| `.env.example` | Credential template |
| `tests/conftest.py` | Add `src/` to `sys.path` |
| `tests/test_db.py` | db.py unit tests (mock neo4j driver) |
| `tests/test_ai.py` | ai.py unit tests (mock OpenAI client) |
| `tests/test_service.py` | service.py unit tests (mock db + ai) |

---

### Task 1: Project Bootstrap

**Files:**
- Create: `requirements.txt`
- Create: `.env.example`
- Create: `src/config.py`
- Create: `tests/conftest.py`

- [ ] **Step 1: Create `requirements.txt`**

```text
neo4j==5.20.0
openai==1.35.0
python-dotenv==1.0.1
pytest==8.2.2
pytest-mock==3.14.0
```

- [ ] **Step 2: Create `.env.example`**

```text
NEO4J_URI=neo4j+s://<your-id>.databases.neo4j.io
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your-auradb-password
OPENAI_API_KEY=sk-...
```

- [ ] **Step 3: Copy `.env.example` to `.env` and fill in real credentials**

```bash
cp .env.example .env
# Edit .env with your AuraDB URI/password and OpenAI key
```

- [ ] **Step 4: Create `src/config.py`**

```python
import os
from dotenv import load_dotenv

load_dotenv()

NEO4J_URI = os.getenv("NEO4J_URI", "")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

MAX_RELATED = 3
MIN_STRENGTH = 0.6
MAX_EDGES_PER_NODE = 5
```

- [ ] **Step 5: Create `tests/conftest.py`**

```python
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
```

- [ ] **Step 6: Install dependencies**

```bash
pip install -r requirements.txt
```

- [ ] **Step 7: Verify pytest can collect (no errors)**

```bash
pytest tests/ --collect-only
```

Expected: `no tests ran` — collection succeeds without error.

- [ ] **Step 8: Commit**

```bash
git add requirements.txt .env.example src/config.py tests/conftest.py
git commit -m "chore: bootstrap project with deps and config"
```

---

### Task 2: db.py — Neo4j Layer

**Files:**
- Create: `src/db.py`
- Create: `tests/test_db.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_db.py
import pytest
from unittest.mock import MagicMock


@pytest.fixture
def mock_driver(mocker):
    mock_drv = MagicMock()
    mocker.patch("db.get_driver", return_value=mock_drv)
    return mock_drv


def _session(mock_driver):
    mock_session = MagicMock()
    mock_driver.session.return_value.__enter__ = MagicMock(return_value=mock_session)
    mock_driver.session.return_value.__exit__ = MagicMock(return_value=False)
    return mock_session


def test_setup_constraints_runs_cypher(mock_driver):
    session = _session(mock_driver)
    from db import setup_constraints
    setup_constraints()
    cypher = session.run.call_args[0][0]
    assert "CREATE CONSTRAINT" in cypher
    assert "idea_unique" in cypher


def test_create_node_calls_execute_write(mock_driver):
    session = _session(mock_driver)
    from db import create_node
    create_node("Black holes", "concept", 0.95)
    session.execute_write.assert_called_once()


def test_find_node_returns_none_when_missing(mock_driver):
    session = _session(mock_driver)
    session.execute_read.return_value = None
    from db import find_node
    assert find_node("nonexistent") is None


def test_find_node_returns_dict_when_found(mock_driver):
    session = _session(mock_driver)
    session.execute_read.return_value = {"text": "Black holes", "type": "concept"}
    from db import find_node
    assert find_node("Black holes") == {"text": "Black holes", "type": "concept"}


def test_create_relationship_calls_execute_write(mock_driver):
    session = _session(mock_driver)
    from db import create_relationship
    create_relationship("Black holes", "Event horizon", "RELATES_TO", 0.8)
    session.execute_write.assert_called_once()


def test_get_neighbors_returns_list(mock_driver):
    session = _session(mock_driver)
    session.execute_read.return_value = [
        {"text": "Event horizon", "rel": "RELATES_TO", "strength": 0.8}
    ]
    from db import get_neighbors
    result = get_neighbors("Black holes")
    assert result == [{"text": "Event horizon", "rel": "RELATES_TO", "strength": 0.8}]
```

- [ ] **Step 2: Run tests — verify they fail**

```bash
pytest tests/test_db.py -v
```

Expected: `ModuleNotFoundError: No module named 'db'`

- [ ] **Step 3: Create `src/db.py`**

```python
from neo4j import GraphDatabase
import config

_driver = None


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
```

- [ ] **Step 4: Run tests — verify they pass**

```bash
pytest tests/test_db.py -v
```

Expected: `6 passed`

- [ ] **Step 5: Commit**

```bash
git add src/db.py tests/test_db.py
git commit -m "feat: add Neo4j AuraDB layer (db.py)"
```

---

### Task 3: ai.py — OpenAI Layer

**Files:**
- Create: `src/ai.py`
- Create: `tests/test_ai.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_ai.py
import json
import pytest
from unittest.mock import MagicMock


@pytest.fixture
def mock_openai(mocker):
    mock_client = MagicMock()
    mocker.patch("ai.get_client", return_value=mock_client)
    return mock_client


def _fake_response(concepts: list[dict]):
    content = json.dumps({"concepts": concepts})
    mock_resp = MagicMock()
    mock_resp.choices[0].message.content = content
    return mock_resp


def test_generate_returns_list_of_dicts(mock_openai):
    concepts = [
        {"text": "Event horizon", "type": "concept", "strength": 0.9},
        {"text": "Singularity", "type": "concept", "strength": 0.85},
        {"text": "Time dilation", "type": "concept", "strength": 0.8},
    ]
    mock_openai.chat.completions.create.return_value = _fake_response(concepts)
    from ai import generate_related_concepts
    result = generate_related_concepts("Black holes")
    assert len(result) == 3
    assert result[0]["text"] == "Event horizon"
    assert result[0]["strength"] == 0.9


def test_generate_returns_empty_list_on_no_concepts(mock_openai):
    mock_openai.chat.completions.create.return_value = _fake_response([])
    from ai import generate_related_concepts
    assert generate_related_concepts("xyz") == []


def test_generate_passes_input_text_in_prompt(mock_openai):
    mock_openai.chat.completions.create.return_value = _fake_response([])
    from ai import generate_related_concepts
    generate_related_concepts("Black holes")
    call_kwargs = mock_openai.chat.completions.create.call_args[1]
    messages = call_kwargs["messages"]
    assert "Black holes" in messages[0]["content"]
```

- [ ] **Step 2: Run tests — verify they fail**

```bash
pytest tests/test_ai.py -v
```

Expected: `ModuleNotFoundError: No module named 'ai'`

- [ ] **Step 3: Create `src/ai.py`**

```python
import json
from openai import OpenAI
import config

_client = None

_PROMPT = """You are a precise knowledge extraction system.

Task: Generate exactly {n} highly relevant related concepts for the input below.

Rules:
- No metaphors or vague ideas
- Each concept must be directly connected to the input
- Return ONLY valid JSON, nothing else

Input: "{text}"

Output format:
{{"concepts": [{{"text": "concept name", "type": "concept|claim|question", "strength": 0.0}}]}}"""


def get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=config.OPENAI_API_KEY)
    return _client


def generate_related_concepts(text: str) -> list[dict]:
    prompt = _PROMPT.format(n=config.MAX_RELATED, text=text)
    response = get_client().chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0.3,
    )
    data = json.loads(response.choices[0].message.content)
    return data.get("concepts", [])
```

- [ ] **Step 4: Run tests — verify they pass**

```bash
pytest tests/test_ai.py -v
```

Expected: `3 passed`

- [ ] **Step 5: Commit**

```bash
git add src/ai.py tests/test_ai.py
git commit -m "feat: add OpenAI concept generation layer (ai.py)"
```

---

### Task 4: service.py — Pipeline Orchestration

**Files:**
- Create: `src/service.py`
- Create: `tests/test_service.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_service.py
import pytest


@pytest.fixture(autouse=True)
def mock_deps(mocker):
    mocker.patch("service.create_node")
    mocker.patch("service.create_relationship")
    mocker.patch("service.get_neighbors", return_value=[])
    mocker.patch(
        "service.generate_related_concepts",
        return_value=[
            {"text": "Event horizon", "type": "concept", "strength": 0.9},
            {"text": "Singularity", "type": "concept", "strength": 0.85},
            {"text": "Time dilation", "type": "concept", "strength": 0.8},
        ],
    )


def test_process_input_creates_seed_node(mocker):
    mock_create = mocker.patch("service.create_node")
    from service import process_input
    process_input("Black holes")
    mock_create.assert_any_call("Black holes", "concept", 0.95, source="user")


def test_process_input_returns_three_results():
    from service import process_input
    results = process_input("Black holes")
    assert len(results) == 3


def test_process_input_filters_low_strength(mocker):
    mocker.patch(
        "service.generate_related_concepts",
        return_value=[
            {"text": "Event horizon", "type": "concept", "strength": 0.9},
            {"text": "Weak concept", "type": "concept", "strength": 0.3},
        ],
    )
    from service import process_input
    results = process_input("Black holes")
    assert "Weak concept" not in [r["text"] for r in results]


def test_process_input_filters_duplicate_of_seed(mocker):
    mocker.patch(
        "service.generate_related_concepts",
        return_value=[
            {"text": "Black holes", "type": "concept", "strength": 0.9},
            {"text": "Singularity", "type": "concept", "strength": 0.8},
        ],
    )
    from service import process_input
    results = process_input("Black holes")
    assert "Black holes" not in [r["text"] for r in results]


def test_process_input_raises_on_empty_text():
    from service import process_input
    with pytest.raises(ValueError):
        process_input("")


def test_process_input_raises_on_too_long_text():
    from service import process_input
    with pytest.raises(ValueError):
        process_input("x" * 201)


def test_process_input_skips_ai_when_node_at_max_edges(mocker):
    existing = [{"text": f"n{i}", "rel": "RELATES_TO", "strength": 0.8} for i in range(5)]
    mocker.patch("service.get_neighbors", return_value=existing)
    mock_ai = mocker.patch("service.generate_related_concepts")
    from service import process_input
    result = process_input("Black holes")
    mock_ai.assert_not_called()
    assert result == existing
```

- [ ] **Step 2: Run tests — verify they fail**

```bash
pytest tests/test_service.py -v
```

Expected: `ModuleNotFoundError: No module named 'service'`

- [ ] **Step 3: Create `src/service.py`**

```python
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
        return existing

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
```

- [ ] **Step 4: Run tests — verify they pass**

```bash
pytest tests/test_service.py -v
```

Expected: `7 passed`

- [ ] **Step 5: Run full test suite**

```bash
pytest tests/ -v
```

Expected: `16 passed`

- [ ] **Step 6: Commit**

```bash
git add src/service.py tests/test_service.py
git commit -m "feat: add service orchestration layer (service.py)"
```

---

### Task 5: main.py — CLI + Integration

**Files:**
- Create: `src/main.py`

- [ ] **Step 1: Create `src/main.py`**

```python
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from db import setup_constraints
from service import process_input


def main():
    setup_constraints()
    print("Thought Graph — type an idea, press Enter. Ctrl+C to quit.\n")

    while True:
        try:
            text = input("Idea: ").strip()
            if not text:
                continue

            print("Processing...\n")
            results = process_input(text)

            if results:
                print(f"'{text}' connects to:")
                for r in results:
                    print(f"  [{r['strength']:.2f}] {r['text']} ({r['type']})")
            else:
                print("No new connections (node may already be fully connected).")
            print()

        except ValueError as e:
            print(f"Error: {e}\n")
        except KeyboardInterrupt:
            print("\nGoodbye.")
            break


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the CLI (requires real `.env` credentials)**

```bash
python src/main.py
```

Type `Black holes` and press Enter.

Expected output:
```
Thought Graph — type an idea, press Enter. Ctrl+C to quit.

Idea: Black holes
Processing...

'Black holes' connects to:
  [0.90] Event horizon (concept)
  [0.85] Singularity (concept)
  [0.80] Time dilation (concept)
```

- [ ] **Step 3: Expand by typing a connected concept**

Type `Event horizon` and press Enter. Three new concepts should appear and link to it in AuraDB.

- [ ] **Step 4: Verify in AuraDB console**

Open your AuraDB console and run:
```cypher
MATCH (a:Idea)-[r]->(b:Idea) RETURN a.text, type(r), b.text, r.strength
```

Verify all nodes and edges appear correctly.

- [ ] **Step 5: Commit**

```bash
git add src/main.py
git commit -m "feat: add CLI entry point — MVP complete"
```

---

## Self-Review

**Spec coverage:**
- ✅ Node types (concept/claim/question) — `config.py` + `_create_node_tx`
- ✅ Edge types (RELATES_TO; schema supports CAUSES/ANALOGY/CONTRADICTS via `rel_type` param)
- ✅ Node properties: `text`, `type`, `confidence`, `source`, `created_at` — `_create_node_tx`
- ✅ Edge properties: `strength`, `source`, `created_at` — `_create_rel_tx`
- ✅ `MERGE` used everywhere — no duplicate nodes
- ✅ Cypher `UNIQUE` constraint — `setup_constraints()`
- ✅ Strict AI prompt (no metaphors, exactly N concepts, JSON only) — `_PROMPT` in `ai.py`
- ✅ Max 3 related per expansion — `config.MAX_RELATED`
- ✅ Min strength 0.6 — `config.MIN_STRENGTH` + `service.py` filter
- ✅ Max 5 edges per node — `config.MAX_EDGES_PER_NODE` + guard in `process_input`
- ✅ Input validation (empty, >200 chars) — `service.py`
- ✅ Dedup seed vs. related (case-insensitive) — `service.py`
- ✅ Query neighbors — `get_neighbors()` in `db.py`
- ✅ Build order: constraints → node creation → AI → storage → CLI

**Placeholder scan:** None found — all steps contain actual code.

**Type consistency:** `create_node(text, node_type, confidence, source)` — identical signature in `db.py`, `test_db.py`, `test_service.py`. `generate_related_concepts` returns `list[dict]` — consistent across `ai.py`, `test_ai.py`, `service.py`.
