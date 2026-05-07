import logging
from datetime import datetime, timezone

from math import log

from db import (
    create_node, create_relationship, get_neighbors,
    save_embedding, get_embedding,
    increment_usage, get_connectivity, update_expansion_score,
    get_neighbor_confidences, update_confidence,
    create_contradiction, get_node_confidence,
    find_node, get_reasoning_paths,
)
from ai import generate_related_concepts, validate_concepts, embed, _cosine_similarity, detect_contradictions, summarize_reasoning
import config

_logger = logging.getLogger(__name__)


def _utcnow_iso8601() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log_metrics(generated, validated, accepted, rejected_dup, warn_sim, ai_rejected):
    _logger.info(
        f"METRICS generated={generated} validated={validated} "
        f"accepted={accepted} rejected_duplicate={rejected_dup} "
        f"warn_similar={warn_sim} ai_rejected={ai_rejected}"
    )


def compute_expansion_score(confidence: float, usage_count: int, connectivity: int) -> float:
    return (
        0.6 * confidence +
        0.3 * log(1 + usage_count) +
        0.1 * connectivity
    )


def process_input(text: str) -> list[dict]:
    text = text.strip()
    if not text or len(text) > 200:
        raise ValueError("Input must be 1–200 characters")

    create_node(text, "concept", config.SEED_CONFIDENCE, source="user")
    seed_usage = increment_usage(text)
    _logger.info(f"USAGE_INCREMENT: node='{text}' usage={seed_usage}")

    existing = get_neighbors(text)
    if len(existing) >= config.MAX_EDGES_PER_NODE:
        seed_connectivity = get_connectivity(text)
        seed_score = compute_expansion_score(config.SEED_CONFIDENCE, seed_usage, seed_connectivity)
        update_expansion_score(text, seed_score)
        _logger.info(f"SCORE_UPDATE: node='{text}' score={seed_score:.4f} connectivity={seed_connectivity}")
        return [{"text": n["text"], "type": n["rel"], "strength": n["strength"]} for n in existing]

    # Step 1: Generate
    raw_concepts = generate_related_concepts(text)
    generated_count = len(raw_concepts)

    # Step 2: Basic filters
    basic_filtered = []
    for concept in raw_concepts:
        concept_text = concept.get("text", "").strip()
        concept_type = concept.get("type", "concept")
        strength = float(concept.get("strength", 0.7))
        if not concept_text or len(concept_text) > 200:
            continue
        if strength < config.MIN_STRENGTH:
            continue
        if concept_text.lower() == text.lower():
            continue
        basic_filtered.append({"text": concept_text, "type": concept_type, "strength": strength})

    validated_count = len(basic_filtered)
    if not basic_filtered:
        _logger.info("EARLY_EXIT: 0 candidates after basic filter")
        _log_metrics(generated_count, validated_count, 0, 0, 0, 0)
        return []

    # Step 3: AI validation
    validation_result = validate_concepts(text, basic_filtered)
    accepted_by_ai = validation_result["accepted"]
    rejected_by_ai = validation_result["rejected"]
    ai_rejected_count = len(rejected_by_ai)

    for r in rejected_by_ai:
        prefix = "REJECT_VAGUE" if r.get("reason") == "vague" else "REJECT_IRRELEVANT"
        _logger.info(f"{prefix}: '{r['text']}'")

    if not accepted_by_ai:
        _logger.info("EARLY_EXIT: 0 candidates after validation")
        _log_metrics(generated_count, validated_count, 0, 0, 0, ai_rejected_count)
        return []

    # Step 4: Deterministic sort — highest confidence first, alpha tie-break
    accepted_by_ai.sort(key=lambda x: (-x["confidence"], x["text"].lower()))

    # Step 5: Preload neighbor embeddings in one batch
    neighbor_texts = [n["text"] for n in existing]
    neighbor_emb_map: dict[str, list[float]] = {}
    for t in neighbor_texts:
        cached = get_embedding(t)
        if cached is not None:
            neighbor_emb_map[t] = cached

    missing = [t for t in neighbor_texts if t not in neighbor_emb_map]
    if missing:
        missing_embs = embed(missing)
        if missing_embs and len(missing_embs) == len(missing):
            for t, emb_vec in zip(missing, missing_embs):
                neighbor_emb_map[t] = emb_vec
                save_embedding(t, emb_vec)
        elif missing_embs:
            _logger.warning(f"EMBED_FAIL: neighbor batch returned {len(missing_embs)}/{len(missing)} vectors")
        else:
            _logger.warning("EMBED_FAIL: neighbor batch returned no vectors")

    refs_texts: list[str] = list(neighbor_emb_map.keys())
    refs_embeddings: list[list[float]] = [neighbor_emb_map[t] for t in refs_texts]

    # Step 6: Batch embed candidates + integrity guard
    candidate_texts = [c["text"] for c in accepted_by_ai]
    candidate_embeddings = embed(candidate_texts)

    if not candidate_embeddings:
        _logger.error("EMBED_FAIL: candidates")
        _log_metrics(generated_count, validated_count, 0, 0, 0, ai_rejected_count)
        return []

    if len(candidate_embeddings) != len(accepted_by_ai):
        _logger.warning(
            f"EMBED_FAIL: expected {len(accepted_by_ai)} candidate vectors, "
            f"got {len(candidate_embeddings)}"
        )
        # truncate to shortest to avoid silent drops
        accepted_by_ai = accepted_by_ai[:len(candidate_embeddings)]

    valid_candidates, valid_embeddings = [], []
    for concept, emb_vec in zip(accepted_by_ai, candidate_embeddings):
        if len(emb_vec) != config.EMBEDDING_DIM:
            _logger.warning(
                f"EMBED_DIM_MISMATCH: '{concept['text']}' "
                f"got {len(emb_vec)}, expected {config.EMBEDDING_DIM}"
            )
            continue
        valid_candidates.append(concept)
        valid_embeddings.append(emb_vec)

    # Step 7: Sequential dedup
    accepted_so_far: list[tuple[dict, list[float]]] = []
    rejected_duplicate_count = 0
    warn_similar_count = 0

    for concept, emb_vec in zip(valid_candidates, valid_embeddings):
        cur_refs_emb = refs_embeddings + [e for _, e in accepted_so_far]
        cur_refs_txt = refs_texts + [c["text"] for c, _ in accepted_so_far]

        if not cur_refs_emb:
            sim, matched = 0.0, None
        else:
            sims = [_cosine_similarity(emb_vec, r) for r in cur_refs_emb]
            idx = sims.index(max(sims))
            sim = sims[idx]
            matched = cur_refs_txt[idx]

        if sim > config.SIMILARITY_REJECT:
            _logger.info(f"REJECT_DUPLICATE: '{concept['text']}' ~ '{matched}' (sim={sim:.2f})")
            rejected_duplicate_count += 1
            continue
        elif sim > config.SIMILARITY_WARN:
            _logger.info(f"WARN_SIMILAR: '{concept['text']}' ~ '{matched}' (sim={sim:.2f})")
            warn_similar_count += 1
        else:
            _logger.info(f"ACCEPT: '{concept['text']}'")

        accepted_so_far.append((concept, emb_vec))

    accepted_count = len(accepted_so_far)

    # Step 8: Store nodes, embeddings, relationships
    validated_at = _utcnow_iso8601()
    for concept, emb_vec in accepted_so_far:
        create_node(
            concept["text"], concept["type"], concept["confidence"],
            source="ai",
            validated_at=validated_at,
            validator_version=config.VALIDATOR_VERSION,
        )
        save_embedding(concept["text"], emb_vec)
        create_relationship(text, concept["text"], "RELATES_TO", concept["strength"])
        _logger.info(f"STORED: '{concept['text']}'")

    # Step 9: Dynamic confidence update (two-pass for determinism)
    nodes_to_update = [(text, config.SEED_CONFIDENCE)] + [
        (concept["text"], concept["confidence"]) for concept, _ in accepted_so_far
    ]
    # Pass 1: compute all updates without writing (snapshot semantics)
    confidence_updates: dict[str, tuple[float, int]] = {}  # node_text -> (new_conf, neighbor_count)
    for node_text, base_conf in nodes_to_update:
        neighbor_confidences = get_neighbor_confidences(node_text)
        if not neighbor_confidences:
            continue
        avg_conf = sum(neighbor_confidences) / len(neighbor_confidences)
        new_conf = min(1.0, base_conf + 0.1 * avg_conf)
        confidence_updates[node_text] = (new_conf, len(neighbor_confidences))

    # Pass 2: apply updates and log
    for node_text, base_conf in nodes_to_update:
        if node_text not in confidence_updates:
            continue
        new_conf, neighbor_count = confidence_updates[node_text]
        update_confidence(node_text, new_conf)
        _logger.info(
            f"CONF_UPDATE: node='{node_text}' old={base_conf:.4f} "
            f"new={new_conf:.4f} neighbors={neighbor_count}"
        )

    # Step 10: Expansion scores using post-confidence-update values
    for concept, _ in accepted_so_far:
        node_text = concept["text"]
        final_conf = confidence_updates[node_text][0] if node_text in confidence_updates else concept["confidence"]
        node_connectivity = get_connectivity(node_text)
        node_score = compute_expansion_score(final_conf, 0, node_connectivity)
        update_expansion_score(node_text, node_score)
        _logger.info(f"SCORE_UPDATE: node='{node_text}' score={node_score:.4f} connectivity={node_connectivity}")

    final_seed_conf = confidence_updates[text][0] if text in confidence_updates else config.SEED_CONFIDENCE
    seed_connectivity = get_connectivity(text)
    seed_score = compute_expansion_score(final_seed_conf, seed_usage, seed_connectivity)
    update_expansion_score(text, seed_score)
    _logger.info(f"SCORE_UPDATE: node='{text}' score={seed_score:.4f} connectivity={seed_connectivity}")

    # Step 11: Contradiction detection
    accepted_texts = [c["text"] for c, _ in accepted_so_far]
    existing_texts = [n["text"] for n in existing] + [text]
    contradiction_pairs = detect_contradictions(text, accepted_texts, existing_texts)

    for a, b in contradiction_pairs:
        a_conf = confidence_updates[a][0] if a in confidence_updates else get_node_confidence(a)
        b_conf = confidence_updates[b][0] if b in confidence_updates else get_node_confidence(b)
        if a_conf >= 0.7 and b_conf >= 0.7:
            create_contradiction(a, b)
            _logger.info(f"CONTRADICTION: '{a}' ↔ '{b}'")

    _log_metrics(
        generated_count, validated_count, accepted_count,
        rejected_duplicate_count, warn_similar_count, ai_rejected_count,
    )

    return [c for c, _ in accepted_so_far]


_CONTRADICTION_SCORE_PENALTY = 0.5


def answer_query(query: str) -> dict:
    query = query.strip()

    if find_node(query) is None:
        summary = summarize_reasoning([f"Direct query: {query}"])
        _logger.info(f"REASONING: query='{query}' paths=0 selected=0")
        return {"query": query, "paths": [], "summary": summary}

    raw_paths = get_reasoning_paths(query, depth=2)
    if not raw_paths:
        summary = summarize_reasoning([f"Direct query: {query}"])
        _logger.info(f"REASONING: query='{query}' paths=0 selected=0")
        return {"query": query, "paths": [], "summary": summary}

    scored = []
    for path in raw_paths:
        confs = path["node_confidences"]
        exp_scores = path["node_expansion_scores"]
        avg_conf = sum(confs) / len(confs) if confs else 0.0
        avg_exp = sum(exp_scores) / len(exp_scores) if exp_scores else 0.0
        base_score = avg_conf + avg_exp
        has_contradiction = "CONTRADICTS" in path["relations"]
        final_score = base_score * _CONTRADICTION_SCORE_PENALTY if has_contradiction else base_score
        scored.append((path, final_score, has_contradiction))

    scored.sort(key=lambda x: -x[1])
    top = scored[:5]

    traces = []
    for path, _, has_contradiction in top:
        trace = " → ".join(path["nodes"])
        if has_contradiction:
            trace += " [CONTRADICTS]"
        traces.append(trace)

    summary = summarize_reasoning(traces)
    _logger.info(f"REASONING: query='{query}' paths={len(raw_paths)} selected={len(top)}")

    return {"query": query, "paths": traces, "summary": summary}
