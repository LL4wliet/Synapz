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
    assert len(result) == 5
    assert all("type" in r for r in result)
    assert all("rel" not in r for r in result)
