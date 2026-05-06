# Smarter Connections — Design Spec

**Date:** 2026-05-06
**Scope:** Upgrade 1 of Thought Graph (NextStep.md)
**Goal:** Replace naive concept storage with a three-stage quality pipeline: AI validation → semantic deduplication via embeddings → structured observability.

---

## Problem

Current `process_input` stores every AI-generated concept that passes basic strength/length filters. This causes:
- Vague terms ("impact", "things") entering the graph
- Near-duplicate concepts diluting graph quality
- No visibility into why concepts were accepted or rejected

---

## Architecture Changes

### `config.py`

Add:
```python
SIMILARITY_REJECT = 0.90   # above this → reject as duplicate
SIMILARITY_WARN   = 0.80   # between warn+reject → accept but log
EMBEDDING_MODEL   = "text-embedding-3-small"
EMBEDDING_DIM     = 1536
VALIDATOR_VERSION = "v1"   # bump when validation prompt changes
```

---

### `db.py`

Two new functions, plus `create_node` signature extended with two new optional params (`validated_at`, `validator_version`) stored via `_create_node_tx`.

**`save_embedding(text: str, embedding: list[float]) -> None`**
- MERGE embedding onto existing Idea node as property `embedding`
- Does not create nodes — node must already exist

**`get_embedding(text: str) -> list[float] | None`**
- Returns cached embedding from node, or `None` if not stored

---

### `ai.py`

Three additions:

**`_cosine_similarity(a: list[float], b: list[float]) -> float`** (private)

Exact formula:
```python
from math import sqrt
dot = sum(x * y for x, y in zip(a, b))
na  = sqrt(sum(x * x for x in a))
nb  = sqrt(sum(y * y for y in b))
return 0.0 if na == 0 or nb == 0 else dot / (na * nb)
```

Both vectors normalized inside the function. Thresholds (0.80 / 0.90) are reliable across environments.

---

**`embed(texts: list[str]) -> list[list[float]]`**

- Model: `text-embedding-3-small` (dimension: 1536)
- Single batched API call — never called per-concept
- Returns one embedding per input text, preserving order
- Returns `[]` on API error (logged)

---

**`validate_concepts(seed: str, candidates: list[dict]) -> dict`**

Single batched AI call. Returns:
```python
{
    "accepted": [{"text": "...", "type": "...", "strength": 0.0, "confidence": 0.0}],
    "rejected": [{"text": "...", "reason": "vague" | "irrelevant"}]
}
```

Validation prompt checks each candidate against seed for:
1. Direct relevance (not loose association) — `irrelevant` if fails
2. Specificity (not vague: "things", "stuff", "impact", "aspects", "factors") — `vague` if fails

Returns `confidence` (0–1) for each accepted concept — distinct from `strength` (edge weight from generation).

---

### `service.py`

#### Node schema additions

When storing accepted concepts via `create_node`:
- `confidence` — from AI validation (existing field, now set correctly)
- `validated_at` — UTC ISO 8601 timestamp (e.g., `2026-05-06T12:34:56Z`)
- `validator_version` — from `config.VALIDATOR_VERSION`

#### Updated `process_input` pipeline

```
Step 1: generate concepts
        generate_related_concepts(text)

Step 2: basic filters (unchanged)
        skip: empty text, len > 200, strength < MIN_STRENGTH, exact-match seed

Step 3: AI validation (batched)
        validate_concepts(seed, candidates)
        log each rejected: REJECT_VAGUE / REJECT_IRRELEVANT with reason
        early exit: if accepted == [] → log "EARLY_EXIT: 0 candidates after validation" + return []

Step 4: deterministic sort
        accepted.sort(key=lambda x: (-x["confidence"], x["text"].lower()))
        guarantees: same input → same accepted set across runs

Step 5: preload neighbor embeddings (before dedup loop)
        existing = get_neighbors(text)
        for each neighbor:
            emb = get_embedding(neighbor["text"])
            collect missing (emb is None)
        batch-embed all missing neighbors in one call
        save missing embeddings to Neo4j
        now all neighbor embeddings are in memory

        refs_embeddings = [emb for each neighbor]
        refs_texts      = [text for each neighbor]   # parallel, for log mapping

Step 6: embedding integrity guard
        batch-embed all accepted candidates in one call
        if embed() returns [] (API error) → log "EMBED_FAIL: candidates" + return []
        assert all embeddings have len == EMBEDDING_DIM
        if mismatch: log + skip that candidate

Step 7: sequential dedup loop
        accepted_so_far = []   # list of (concept_dict, embedding)

        for candidate, emb in zip(sorted_accepted, candidate_embeddings):
            refs_emb  = refs_embeddings + [e for _, e in accepted_so_far]
            refs_txt  = refs_texts      + [c["text"] for c, _ in accepted_so_far]

            if not refs_emb:
                sim, matched = 0.0, None
            else:
                sims   = [_cosine_similarity(emb, r) for r in refs_emb]
                idx    = sims.index(max(sims))
                sim    = sims[idx]
                matched = refs_txt[idx]

            if sim > SIMILARITY_REJECT:
                log f"REJECT_DUPLICATE: '{candidate['text']}' ~ '{matched}' (sim={sim:.2f})"
                continue
            elif sim > SIMILARITY_WARN:
                log f"WARN_SIMILAR: '{candidate['text']}' ~ '{matched}' (sim={sim:.2f})"
            else:
                log f"ACCEPT: '{candidate['text']}'"

            accepted_so_far.append((candidate, emb))

Step 8: store accepted concepts
        for concept, emb in accepted_so_far:
            create_node(
                text=concept["text"],
                node_type=concept["type"],
                confidence=concept["confidence"],
                source="ai",
                validated_at=utcnow_iso8601(),
                validator_version=config.VALIDATOR_VERSION,
            )
            save_embedding(concept["text"], emb)
            create_relationship(text, concept["text"], "RELATES_TO", concept["strength"])
            log f"STORED: '{concept['text']}'"

Step 9: metrics log
        log f"METRICS generated={generated_count} validated={validated_count} "
              f"accepted={accepted_count} rejected_duplicate={rejected_duplicate_count} "
              f"warn_similar={warn_similar_count}"

Step 10: return [c for c, _ in accepted_so_far]
```

#### Metrics counters

Tracked per `process_input` call, logged at Step 9:

| Counter | Incremented when |
|---------|-----------------|
| `generated_count` | each concept from `generate_related_concepts` |
| `validated_count` | each concept passing Step 2 basic filters |
| `ai_rejected_count` | each concept rejected by `validate_concepts` (vague or irrelevant) |
| `accepted_count` | each concept stored in Step 8 (includes warn_similar) |
| `rejected_duplicate_count` | sim > SIMILARITY_REJECT |
| `warn_similar_count` | SIMILARITY_WARN < sim ≤ SIMILARITY_REJECT (subset of accepted_count) |

Invariant: `validated_count = accepted_count + rejected_duplicate_count + ai_rejected_count`

Note: `warn_similar_count` is a diagnostic sub-counter of `accepted_count`, not a separate category. `accepted_count = accepted_clean + warn_similar_count`.

---

## Embedding Model Spec

| Property | Value |
|----------|-------|
| Model | `text-embedding-3-small` |
| Dimension | 1536 |
| Timestamp format | UTC ISO 8601 (`2026-05-06T12:34:56Z`) |
| Normalization | Applied inside `_cosine_similarity` per call |

---

## Idempotency Contract

Repeated runs of the same seed are safe:
- `MERGE` in `create_node` and `create_relationship` prevents graph duplication
- `save_embedding` uses MERGE — re-writing same embedding is a no-op
- May re-run embedding API calls but produces identical results
- Metrics counters reset per call, not cumulative

---

## Similarity Thresholds

| sim range | action | log prefix |
|-----------|--------|------------|
| > 0.90 | reject | `REJECT_DUPLICATE` |
| 0.80 – 0.90 | accept + warn | `WARN_SIMILAR` |
| < 0.80 | accept | `ACCEPT` |

Dedup compares against: existing neighbor embeddings + already-accepted candidates in current batch.
**Does NOT compare against seed.** Scope is local (current node's neighborhood only).

---

## Acceptance Checklist

A run is correct if:

- [ ] Same input produces same accepted set (order + content) across repeated runs
- [ ] No duplicate nodes or edges after repeated runs on same seed
- [ ] Every concept logged as REJECT, WARN, or ACCEPT with similarity value where applicable
- [ ] Counters reconcile: `validated_count = accepted_count + rejected_duplicate_count + warn_similar_count + ai_rejected_count`
- [ ] No embedding dimension mismatches during normal operation (all 1536-dim)
- [ ] `validated_at` stored in UTC ISO 8601 format on every accepted node
