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
