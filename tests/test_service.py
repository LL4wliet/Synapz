import math
import pytest


@pytest.fixture(autouse=True)
def mock_deps(mocker):
    mocker.patch("service.create_node")
    mocker.patch("service.create_relationship")
    mocker.patch("service.get_neighbors", return_value=[])
    mocker.patch("service.save_embedding")
    mocker.patch("service.get_embedding", return_value=None)
    mocker.patch("service.increment_usage", return_value=1)
    mocker.patch("service.get_connectivity", return_value=2)
    mocker.patch("service.update_expansion_score")
    mocker.patch("service.get_neighbor_confidences", return_value=[0.8, 0.9])
    mocker.patch("service.update_confidence")
    mocker.patch("service.detect_contradictions", return_value=[])
    mocker.patch("service.create_contradiction")
    mocker.patch("service.get_node_confidence", return_value=0.9)
    mocker.patch("service.find_node", return_value={"text": "Black holes", "confidence": 0.95})
    mocker.patch("service.get_reasoning_paths", return_value=[])
    mocker.patch("service.summarize_reasoning", return_value="")
    mocker.patch(
        "service.generate_related_concepts",
        return_value=[
            {"text": "Event horizon", "type": "concept", "strength": 0.9},
            {"text": "Singularity",   "type": "concept", "strength": 0.85},
            {"text": "Time dilation", "type": "concept", "strength": 0.8},
        ],
    )

    def _validate_passthrough(seed, candidates):
        return {
            "accepted": [{**c, "confidence": 0.9} for c in candidates],
            "rejected": [],
        }
    mocker.patch("service.validate_concepts", side_effect=_validate_passthrough)

    def _embed_orthogonal(texts):
        result = []
        for i in range(len(texts)):
            emb = [0.0] * 1536
            emb[i % 1536] = 1.0
            result.append(emb)
        return result
    mocker.patch("service.embed", side_effect=_embed_orthogonal)


# ── existing tests (unchanged) ──────────────────────────────────────────────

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
            {"text": "Weak concept",  "type": "concept", "strength": 0.3},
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
    mock_update = mocker.patch("service.update_expansion_score")
    from service import process_input
    result = process_input("Black holes")
    mock_ai.assert_not_called()
    assert len(result) == 5
    assert all("type" in r for r in result)
    assert all("rel" not in r for r in result)
    mock_update.assert_called_once()
    assert mock_update.call_args[0][0] == "Black holes"


# ── new tests ────────────────────────────────────────────────────────────────

def test_process_input_calls_validate_concepts(mocker):
    mock_validate = mocker.patch(
        "service.validate_concepts",
        side_effect=lambda seed, candidates: {
            "accepted": [{**c, "confidence": 0.9} for c in candidates],
            "rejected": [],
        },
    )
    from service import process_input
    process_input("Black holes")
    mock_validate.assert_called_once()
    assert mock_validate.call_args[0][0] == "Black holes"


def test_process_input_early_exit_when_all_rejected_by_ai(mocker):
    mocker.patch(
        "service.validate_concepts",
        return_value={"accepted": [], "rejected": [{"text": "Event horizon", "reason": "irrelevant"}]},
    )
    from service import process_input
    assert process_input("Black holes") == []


def test_process_input_sorts_by_confidence_desc(mocker):
    mocker.patch(
        "service.validate_concepts",
        return_value={
            "accepted": [
                {"text": "Low conf",  "type": "concept", "strength": 0.8, "confidence": 0.5},
                {"text": "High conf", "type": "concept", "strength": 0.9, "confidence": 0.95},
            ],
            "rejected": [],
        },
    )
    from service import process_input
    results = process_input("Black holes")
    assert results[0]["text"] == "High conf"
    assert results[1]["text"] == "Low conf"


def test_process_input_semantic_dedup_rejects_similar(mocker):
    mocker.patch(
        "service.validate_concepts",
        return_value={
            "accepted": [
                {"text": "Event horizon",     "type": "concept", "strength": 0.9,  "confidence": 0.9},
                {"text": "Horizon duplicate", "type": "concept", "strength": 0.85, "confidence": 0.85},
            ],
            "rejected": [],
        },
    )
    # emb_a = [1, 0, ...]; emb_b has cos(a,b)=0.95 > SIMILARITY_REJECT
    emb_a = [1.0] + [0.0] * 1535
    b1 = 0.95
    emb_b = [b1, math.sqrt(1 - b1 ** 2)] + [0.0] * 1534
    mocker.patch("service.embed", return_value=[emb_a, emb_b])
    from service import process_input
    results = process_input("Black holes")
    assert len(results) == 1
    assert results[0]["text"] == "Event horizon"


def test_process_input_saves_embeddings_for_accepted(mocker):
    mock_save = mocker.patch("service.save_embedding")
    from service import process_input
    process_input("Black holes")
    assert mock_save.call_count == 3


def test_process_input_early_exit_on_embed_fail(mocker):
    mocker.patch("service.embed", return_value=[])
    from service import process_input
    assert process_input("Black holes") == []


def test_process_input_preloads_missing_neighbor_embeddings(mocker):
    neighbor = {"text": "Gravity", "rel": "RELATES_TO", "strength": 0.8}
    mocker.patch("service.get_neighbors", return_value=[neighbor])
    mocker.patch("service.get_embedding", return_value=None)
    embed_calls = []

    def _track_embed(texts):
        embed_calls.append(list(texts))
        return [[0.0] * 1536 for _ in texts]

    mocker.patch("service.embed", side_effect=_track_embed)
    mock_save = mocker.patch("service.save_embedding")

    from service import process_input
    process_input("Black holes")

    all_embedded = [t for call in embed_calls for t in call]
    assert "Gravity" in all_embedded
    saved_texts = [call[0][0] for call in mock_save.call_args_list]
    assert "Gravity" in saved_texts


def test_process_input_calls_increment_usage_with_seed(mocker):
    mock_inc = mocker.patch("service.increment_usage", return_value=1)
    from service import process_input
    process_input("Black holes")
    mock_inc.assert_called_once_with("Black holes")


def test_process_input_updates_expansion_score_for_seed_and_accepted(mocker):
    mock_update = mocker.patch("service.update_expansion_score")
    from service import process_input
    process_input("Black holes")
    # seed (1) + 3 accepted concepts = 4 total score updates
    assert mock_update.call_count == 4
    updated_texts = [call[0][0] for call in mock_update.call_args_list]
    assert "Black holes" in updated_texts


def test_compute_expansion_score_formula():
    import math
    import pytest
    from service import compute_expansion_score
    score = compute_expansion_score(confidence=0.8, usage_count=4, connectivity=3)
    expected = 0.6 * 0.8 + 0.3 * math.log(5) + 0.1 * 3
    assert score == pytest.approx(expected)


def test_process_input_calls_update_confidence_for_accepted_nodes(mocker):
    mock_update_conf = mocker.patch("service.update_confidence")
    from service import process_input
    process_input("Black holes")
    # seed (1) + 3 accepted = 4 calls
    assert mock_update_conf.call_count == 4
    updated_texts = [call[0][0] for call in mock_update_conf.call_args_list]
    assert "Black holes" in updated_texts


def test_process_input_skips_confidence_update_when_no_neighbors(mocker):
    mocker.patch("service.get_neighbor_confidences", return_value=[])
    mock_update_conf = mocker.patch("service.update_confidence")
    from service import process_input
    process_input("Black holes")
    mock_update_conf.assert_not_called()


def test_process_input_confidence_capped_at_one(mocker):
    mocker.patch("service.get_neighbor_confidences", return_value=[1.0, 1.0])
    mock_update_conf = mocker.patch("service.update_confidence")
    from service import process_input
    process_input("Black holes")
    for call in mock_update_conf.call_args_list:
        new_conf = call[0][1]
        assert new_conf <= 1.0


def test_process_input_confidence_increases_with_high_confidence_neighbors(mocker):
    mocker.patch("service.get_neighbor_confidences", return_value=[1.0])
    mock_update_conf = mocker.patch("service.update_confidence")
    from service import process_input
    process_input("Black holes")
    # base_conf for accepted nodes = 0.9 (autouse validate passthrough sets confidence=0.9)
    # new_conf = min(1.0, 0.9 + 0.1 * 1.0) = 1.0
    for call in mock_update_conf.call_args_list:
        node_text, new_conf = call[0]
        if node_text != "Black holes":
            assert new_conf == pytest.approx(min(1.0, 0.9 + 0.1 * 1.0))


def test_process_input_does_not_call_update_confidence_on_early_exit(mocker):
    mocker.patch(
        "service.validate_concepts",
        return_value={"accepted": [], "rejected": [{"text": "Event horizon", "reason": "irrelevant"}]},
    )
    mock_update_conf = mocker.patch("service.update_confidence")
    from service import process_input
    process_input("Black holes")
    mock_update_conf.assert_not_called()


def test_process_input_calls_detect_contradictions(mocker):
    mock_detect = mocker.patch("service.detect_contradictions", return_value=[])
    from service import process_input
    process_input("Black holes")
    mock_detect.assert_called_once()
    args = mock_detect.call_args[0]
    assert args[0] == "Black holes"


def test_process_input_creates_contradiction_for_pair(mocker):
    mocker.patch(
        "service.detect_contradictions",
        return_value=[("Event horizon", "Singularity")],
    )
    mock_create_contra = mocker.patch("service.create_contradiction")
    from service import process_input
    process_input("Black holes")
    mock_create_contra.assert_called_once_with("Event horizon", "Singularity")


def test_process_input_skips_contradiction_below_threshold(mocker):
    mocker.patch(
        "service.detect_contradictions",
        return_value=[("Event horizon", "Singularity")],
    )
    mocker.patch("service.get_neighbor_confidences", return_value=[])
    mocker.patch("service.get_node_confidence", return_value=0.5)
    mock_create_contra = mocker.patch("service.create_contradiction")
    from service import process_input
    process_input("Black holes")
    mock_create_contra.assert_not_called()


def test_process_input_no_contradiction_detection_on_early_exit(mocker):
    mocker.patch(
        "service.validate_concepts",
        return_value={"accepted": [], "rejected": [{"text": "x", "reason": "irrelevant"}]},
    )
    mock_detect = mocker.patch("service.detect_contradictions", return_value=[])
    from service import process_input
    process_input("Black holes")
    mock_detect.assert_not_called()


def test_answer_query_calls_get_reasoning_paths(mocker):
    mocker.patch("service.get_reasoning_paths", return_value=[
        {
            "nodes": ["Black holes", "Event horizon"],
            "relations": ["RELATES_TO"],
            "node_confidences": [0.95, 0.9],
            "node_expansion_scores": [1.2, 0.8],
        }
    ])
    mocker.patch("service.summarize_reasoning", return_value="summary text")
    from service import answer_query
    result = answer_query("Black holes")
    assert result["query"] == "Black holes"
    assert result["paths"] == ["Black holes → Event horizon"]
    assert result["summary"] == "summary text"


def test_answer_query_scores_higher_confidence_paths_first(mocker):
    mocker.patch("service.get_reasoning_paths", return_value=[
        {
            "nodes": ["A", "C"],
            "relations": ["RELATES_TO"],
            "node_confidences": [0.5, 0.4],
            "node_expansion_scores": [0.2, 0.1],
        },
        {
            "nodes": ["A", "B"],
            "relations": ["RELATES_TO"],
            "node_confidences": [0.9, 0.8],
            "node_expansion_scores": [2.0, 1.0],
        },
    ])
    mocker.patch("service.summarize_reasoning", return_value="")
    from service import answer_query
    result = answer_query("A")
    assert result["paths"][0] == "A → B"
    assert result["paths"][1] == "A → C"


def test_answer_query_lowers_score_for_contradiction_path(mocker):
    mocker.patch("service.get_reasoning_paths", return_value=[
        {
            "nodes": ["A", "B"],
            "relations": ["CONTRADICTS"],
            "node_confidences": [0.8, 0.8],
            "node_expansion_scores": [1.0, 1.0],
        },
        {
            "nodes": ["A", "C"],
            "relations": ["RELATES_TO"],
            "node_confidences": [0.6, 0.6],
            "node_expansion_scores": [0.7, 0.7],
        },
    ])
    mocker.patch("service.summarize_reasoning", return_value="")
    from service import answer_query
    result = answer_query("A")
    # A→B: base = 0.8 + 1.0 = 1.8, penalized = 0.9
    # A→C: base = 0.6 + 0.7 = 1.3, no penalty
    # A→C ranks first (1.3 > 0.9)
    assert result["paths"][0] == "A → C"
    assert "A → B [CONTRADICTS]" in result["paths"]


def test_answer_query_fallback_when_node_missing(mocker):
    mocker.patch("service.find_node", return_value=None)
    mock_summarize = mocker.patch("service.summarize_reasoning", return_value="fallback summary")
    from service import answer_query
    result = answer_query("Unknown concept")
    assert result["query"] == "Unknown concept"
    assert result["paths"] == []
    assert result["summary"] == "fallback summary"
    mock_summarize.assert_called_once()


def test_answer_query_fallback_when_no_paths(mocker):
    mocker.patch("service.get_reasoning_paths", return_value=[])
    mock_summarize = mocker.patch("service.summarize_reasoning", return_value="fallback")
    from service import answer_query
    result = answer_query("Black holes")
    assert result["paths"] == []
    assert result["summary"] == "fallback"
    mock_summarize.assert_called_once()
