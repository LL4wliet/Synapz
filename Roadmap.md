# 🧠 Thought Graph — Detailed System Architecture (MVP → Scalable)

---

# 1. 🧩 High-Level Architecture

## Core Idea

The system is a pipeline:

User Input
→ AI processes idea
→ Structured data generated
→ Stored in graph
→ Queried + expanded over time

---

## System Components

### 1. Input Layer

* CLI (initially)
* Later: Web UI

### 2. Processing Layer (AI)

* Converts raw text → structured concepts
* Generates relationships
* Assigns confidence

### 3. Storage Layer

* Graph database (Neo4j)

### 4. Logic Layer (Backend)

* Python service controlling:

  * AI calls
  * DB writes
  * validation rules

### 5. Query Layer

* Fetch and expand graph nodes

---

# 2. 🗄️ Core Data Model (VERY IMPORTANT)

## Node Types

### 1. Idea

Represents a concept

Properties:

* id (UUID)
* text (string)
* type (concept | claim | question)
* confidence (float: 0–1)
* created_at (timestamp)
* source (user | ai)

---

### 2. Optional (Future)

* Evidence node
* Source node

Ignore for MVP

---

## Relationship Types

### RELATES_TO

Generic connection

### CAUSES

Causal link

### ANALOGY

Cross-domain similarity

### CONTRADICTS

Conflict

---

## Relationship Properties

* strength (0–1)
* created_at
* source (ai | user)

---

# 3. 🧱 Database Schema (Neo4j)

## Node Example

```json
{
  "text": "Black holes",
  "type": "concept",
  "confidence": 0.95
}
```

## Relationship Example

```json
{
  "type": "RELATES_TO",
  "strength": 0.8
}
```

---

## Cypher Constraints

```cypher
CREATE CONSTRAINT idea_unique IF NOT EXISTS
FOR (n:Idea)
REQUIRE n.text IS UNIQUE;
```

---

# 4. 🔁 Data Flow (Step-by-Step)

## Step 1: Input

User enters:
"Black holes"

---

## Step 2: AI Processing

### Prompt 1 → Concept Extraction

AI returns:

```json
[
  {"text": "Event horizon", "type": "concept"},
  {"text": "Singularity", "type": "concept"},
  {"text": "Time dilation", "type": "concept"}
]
```

---

## Step 3: Backend Validation

Rules:

* Max 3–5 nodes
* No duplicates
* Text length limit

---

## Step 4: Storage

### Create main node

```cypher
MERGE (a:Idea {text: "Black holes"})
```

### Create related nodes + edges

```cypher
MERGE (b:Idea {text: "Event horizon"})
MERGE (a)-[:RELATES_TO {strength: 0.8}]->(b)
```

---

## Step 5: Query + Expand

User selects "Time dilation"

System repeats pipeline

---

# 5. 🧠 AI Layer Design

## Responsibilities

* Generate related ideas
* Classify type
* Assign confidence (optional MVP skip)

---

## Prompt Design (STRICT)

### Prompt: Related Concepts

```
You are a precise knowledge extraction system.

Task:
Generate exactly 3 highly relevant related concepts.

Rules:
- No metaphors
- No vague ideas
- Must be directly connected

Input: "Black holes"

Output JSON:
[
  {"text": "...", "type": "concept"}
]
```

---

## Why strict prompts?

Prevents:

* noise
* hallucination
* useless connections

---

# 6. 🧪 Backend Architecture (Python)

## Modules

### 1. db.py

Handles Neo4j

Functions:

* create_node()
* create_relationship()
* find_node()

---

### 2. ai.py

Handles AI calls

Functions:

* generate_related_concepts(text)

---

### 3. service.py

Main logic layer

Functions:

* process_input(text)

  * call AI
  * validate
  * store in DB

---

### 4. main.py

Entry point

---

# 7. 🔌 API Design (Internal)

## create_node(text, type, confidence)

## connect_nodes(node1, node2, relation, strength)

## generate_related_concepts(text)

## expand_node(text)

---

# 8. 🚫 Anti-Noise System (CRITICAL)

## Rule 1: Limit connections

* Max 5 edges per node (MVP)

## Rule 2: Confidence threshold

* Ignore < 0.6

## Rule 3: No duplicate nodes

* Use MERGE instead of CREATE

## Rule 4: Restrict relationship types

* Only 3–4 types allowed

---

# 9. 📊 Query System

## Get neighbors

```cypher
MATCH (a:Idea {text: $text})-[r]->(b)
RETURN b, r
```

---

## Expand graph

* Recursively fetch depth = 2

---

# 10. 🧠 System Behavior Summary

| Action        | Result          |
| ------------- | --------------- |
| Input idea    | Node created    |
| AI runs       | 3 related nodes |
| Stored        | Graph grows     |
| User explores | Graph expands   |

---

# 11. ⚡ Version 2 (DON’T BUILD NOW)

* Confidence scoring via AI
* Contradiction detection
* Multi-hop reasoning
* UI visualization (React + D3.js)
* Vector embeddings for similarity

---

# 12. 🧭 Build Order (STRICT)

1. Neo4j setup
2. Manual node creation
3. Python DB connection
4. AI concept generation
5. Store AI results
6. Query + expand

---

# 13. 💥 Biggest Risk

> Graph becomes meaningless

Solution:

* Strict prompts
* Limit connections
* Manual inspection early

---

# 14. 🧠 Final Principle

You are NOT building:
"an AI system"

You are building:
"A structured thinking environment"

Everything must support:

* clarity
* structure
* evolution of ideas

---
