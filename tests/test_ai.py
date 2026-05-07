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


def test_generate_uses_correct_model_and_format(mock_openai):
    mock_openai.chat.completions.create.return_value = _fake_response([])
    from ai import generate_related_concepts
    generate_related_concepts("test")
    call_kwargs = mock_openai.chat.completions.create.call_args[1]
    assert call_kwargs["model"] == "gpt-4o-mini"
    assert call_kwargs["response_format"] == {"type": "json_object"}
    assert call_kwargs["temperature"] == 0.3


def test_cosine_similarity_identical_vectors():
    from ai import _cosine_similarity
    v = [1.0, 0.0, 0.0]
    assert abs(_cosine_similarity(v, v) - 1.0) < 1e-9


def test_cosine_similarity_orthogonal_vectors():
    from ai import _cosine_similarity
    a = [1.0, 0.0]
    b = [0.0, 1.0]
    assert abs(_cosine_similarity(a, b)) < 1e-9


def test_cosine_similarity_zero_vector_returns_zero():
    from ai import _cosine_similarity
    assert _cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0


def test_cosine_similarity_known_value():
    from ai import _cosine_similarity
    # [1,1] vs [1,0] → cos(45°) ≈ 0.7071
    result = _cosine_similarity([1.0, 1.0], [1.0, 0.0])
    assert abs(result - 0.7071) < 0.001


def test_embed_returns_list_of_embeddings(mock_openai):
    mock_openai.embeddings.create.return_value.data = [
        MagicMock(embedding=[0.1, 0.2]),
        MagicMock(embedding=[0.3, 0.4]),
    ]
    from ai import embed
    result = embed(["Black holes", "Event horizon"])
    assert result == [[0.1, 0.2], [0.3, 0.4]]


def test_embed_returns_empty_on_api_error(mock_openai):
    mock_openai.embeddings.create.side_effect = Exception("API error")
    from ai import embed
    assert embed(["test"]) == []


def test_embed_returns_empty_for_empty_input(mock_openai):
    from ai import embed
    assert embed([]) == []
    mock_openai.embeddings.create.assert_not_called()


def _fake_validate_response(results: list[dict]):
    import json
    content = json.dumps({"results": results})
    mock_resp = MagicMock()
    mock_resp.choices[0].message.content = content
    return mock_resp


def test_validate_concepts_returns_accepted_and_rejected(mock_openai):
    mock_openai.chat.completions.create.return_value = _fake_validate_response([
        {"text": "Event horizon", "valid": True,  "confidence": 0.9, "reason": ""},
        {"text": "impact",        "valid": False, "confidence": 0.0, "reason": "vague"},
    ])
    from ai import validate_concepts
    result = validate_concepts("Black holes", [
        {"text": "Event horizon", "type": "concept", "strength": 0.9},
        {"text": "impact",        "type": "concept", "strength": 0.7},
    ])
    assert len(result["accepted"]) == 1
    assert result["accepted"][0]["text"] == "Event horizon"
    assert result["accepted"][0]["confidence"] == 0.9
    assert len(result["rejected"]) == 1
    assert result["rejected"][0]["reason"] == "vague"


def test_validate_concepts_returns_empty_for_empty_input(mock_openai):
    from ai import validate_concepts
    result = validate_concepts("test", [])
    assert result == {"accepted": [], "rejected": []}
    mock_openai.chat.completions.create.assert_not_called()


def test_validate_concepts_handles_json_error(mock_openai):
    mock_openai.chat.completions.create.return_value.choices[0].message.content = "not json"
    from ai import validate_concepts
    result = validate_concepts("test", [{"text": "x", "type": "concept", "strength": 0.8}])
    assert result == {"accepted": [], "rejected": []}


def test_validate_concepts_preserves_original_strength(mock_openai):
    mock_openai.chat.completions.create.return_value = _fake_validate_response([
        {"text": "Event horizon", "valid": True, "confidence": 0.85, "reason": ""},
    ])
    from ai import validate_concepts
    result = validate_concepts("Black holes", [
        {"text": "Event horizon", "type": "concept", "strength": 0.72},
    ])
    accepted = result["accepted"][0]
    assert accepted["strength"] == 0.72
    assert accepted["confidence"] == 0.85


def test_detect_contradictions_returns_pairs(mock_openai):
    import json
    mock_openai.chat.completions.create.return_value.choices[0].message.content = json.dumps(
        {"pairs": [{"a": "Event horizon", "b": "Singularity"}]}
    )
    from ai import detect_contradictions
    result = detect_contradictions(
        "Black holes",
        ["Event horizon"],
        ["Singularity", "Time dilation"],
    )
    assert len(result) == 1
    assert result[0] == ("Event horizon", "Singularity")


def test_detect_contradictions_empty_candidates_returns_empty(mock_openai):
    from ai import detect_contradictions
    result = detect_contradictions("Black holes", [], ["Singularity"])
    assert result == []
    mock_openai.chat.completions.create.assert_not_called()


def test_detect_contradictions_empty_existing_returns_empty(mock_openai):
    from ai import detect_contradictions
    result = detect_contradictions("Black holes", ["Event horizon"], [])
    assert result == []
    mock_openai.chat.completions.create.assert_not_called()


def test_detect_contradictions_handles_json_error(mock_openai):
    mock_openai.chat.completions.create.return_value.choices[0].message.content = "not json"
    from ai import detect_contradictions
    result = detect_contradictions("Black holes", ["Event horizon"], ["Singularity"])
    assert result == []


def test_detect_contradictions_deduplicates_pairs(mock_openai):
    import json
    mock_openai.chat.completions.create.return_value.choices[0].message.content = json.dumps(
        {"pairs": [
            {"a": "Event horizon", "b": "Singularity"},
            {"a": "Singularity", "b": "Event horizon"},
        ]}
    )
    from ai import detect_contradictions
    result = detect_contradictions(
        "Black holes",
        ["Event horizon"],
        ["Singularity"],
    )
    assert len(result) == 1


def test_summarize_reasoning_returns_string(mock_openai):
    mock_openai.chat.completions.create.return_value.choices[0].message.content = "Black holes warp spacetime."
    from ai import summarize_reasoning
    result = summarize_reasoning(["Black holes → Event horizon"])
    assert result == "Black holes warp spacetime."


def test_summarize_reasoning_empty_returns_empty(mock_openai):
    from ai import summarize_reasoning
    result = summarize_reasoning([])
    assert result == ""
    mock_openai.chat.completions.create.assert_not_called()


def test_summarize_reasoning_handles_api_error(mock_openai):
    mock_openai.chat.completions.create.side_effect = Exception("API error")
    from ai import summarize_reasoning
    result = summarize_reasoning(["Black holes → Event horizon"])
    assert result == ""


def test_summarize_reasoning_handles_none_content(mock_openai):
    mock_openai.chat.completions.create.return_value.choices[0].message.content = None
    from ai import summarize_reasoning
    result = summarize_reasoning(["Black holes → Event horizon"])
    assert result == ""
    mock_openai.chat.completions.create.assert_called_once()


def test_summarize_reasoning_passes_paths_in_prompt(mock_openai):
    mock_openai.chat.completions.create.return_value.choices[0].message.content = "summary"
    from ai import summarize_reasoning
    summarize_reasoning(["Black holes → Event horizon"])
    call_kwargs = mock_openai.chat.completions.create.call_args[1]
    assert "Black holes → Event horizon" in call_kwargs["messages"][0]["content"]
