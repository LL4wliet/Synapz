# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

**Thought Graph** — persistent, structured reasoning layer where AI stores, refines, and connects ideas as a graph over time. Research/planning phase; no code exists yet.

## Planned Stack

- **Backend**: Python
- **Database**: Neo4j (graph DB)
- **AI**: OpenAI API (or any LLM via API)
- **Frontend**: Basic HTML, or Neo4j Browser for visualization

## Core Data Model

**Node** (Idea):
- `text` — the idea content
- `type` — `concept | claim | question`
- `confidence` — float 0–1
- `created_at` — timestamp

**Edge** (Connection):
- `type` — `causes | relates | analogy | contradicts`
- `strength` — float 0–1

## Architecture

```
User Input
    ↓
Python Backend
    ↓
LLM API → generate related concepts (structured JSON, max 3)
    ↓
Parse response → create Node + Edge objects
    ↓
Neo4j → persist nodes + edges
```

Key constraint: AI output must be tightly prompted — "Return exactly 3 highly relevant related concepts. No fluff. No metaphors." Prevents hallucinated/noisy connections.

## Key Functions to Implement

- `create_node(text, type, confidence)` → Node
- `connect_nodes(node_a, node_b, edge_type, strength)` → Edge
- `generate_related_concepts(node_text)` → list of concept strings
- `expand_graph(seed_text)` → orchestrates the above end-to-end

## Anti-Noise Rules

- Max 3 related concepts per expansion (enforced in prompt)
- Minimum `strength` threshold before persisting an edge
- Deduplicate nodes by normalized text before inserting

## MVP Milestone

Input one idea → AI generates 3 connected ideas → all stored as nodes+edges in Neo4j. That's v1 done.

## Files

- `Roadmap.md` — simplified build steps and milestone definition
