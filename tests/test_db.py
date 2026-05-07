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


def test_create_relationship_rejects_invalid_type(mock_driver):
    from db import create_relationship
    with pytest.raises(ValueError):
        create_relationship("Black holes", "Event horizon", "INVALID_TYPE", 0.8)


def test_get_neighbors_returns_list(mock_driver):
    session = _session(mock_driver)
    session.execute_read.return_value = [
        {"text": "Event horizon", "rel": "RELATES_TO", "strength": 0.8}
    ]
    from db import get_neighbors
    result = get_neighbors("Black holes")
    assert result == [{"text": "Event horizon", "rel": "RELATES_TO", "strength": 0.8}]


def test_save_embedding_calls_execute_write(mock_driver):
    session = _session(mock_driver)
    from db import save_embedding
    save_embedding("Black holes", [0.1, 0.2, 0.3])
    session.execute_write.assert_called_once()


def test_get_embedding_returns_none_when_missing(mock_driver):
    session = _session(mock_driver)
    session.execute_read.return_value = None
    from db import get_embedding
    assert get_embedding("nonexistent") is None


def test_get_embedding_returns_list_when_found(mock_driver):
    session = _session(mock_driver)
    session.execute_read.return_value = [0.1, 0.2, 0.3]
    from db import get_embedding
    assert get_embedding("Black holes") == [0.1, 0.2, 0.3]


def test_create_node_accepts_validated_at_and_version(mock_driver):
    session = _session(mock_driver)
    from db import create_node
    create_node(
        "Black holes", "concept", 0.9, source="ai",
        validated_at="2026-05-06T12:00:00Z", validator_version="v1",
    )
    session.execute_write.assert_called_once()


def test_increment_usage_returns_updated_count(mock_driver):
    session = _session(mock_driver)
    session.execute_write.return_value = 3
    from db import increment_usage
    assert increment_usage("Black holes") == 3


def test_get_connectivity_returns_count(mock_driver):
    session = _session(mock_driver)
    session.execute_read.return_value = 5
    from db import get_connectivity
    assert get_connectivity("Black holes") == 5


def test_update_expansion_score_calls_execute_write(mock_driver):
    session = _session(mock_driver)
    from db import update_expansion_score
    update_expansion_score("Black holes", 1.23)
    session.execute_write.assert_called_once()


def test_get_top_nodes_returns_sorted_list(mock_driver):
    session = _session(mock_driver)
    session.execute_read.return_value = [
        {"text": "A", "expansion_score": 2.0, "usage_count": 3, "confidence": 0.9},
        {"text": "B", "expansion_score": 1.0, "usage_count": 1, "confidence": 0.7},
    ]
    from db import get_top_nodes
    result = get_top_nodes(5)
    assert len(result) == 2
    assert result[0]["text"] == "A"


def test_get_neighbor_confidences_returns_list(mock_driver):
    session = _session(mock_driver)
    session.execute_read.return_value = [0.8, 0.9, 0.7]
    from db import get_neighbor_confidences
    result = get_neighbor_confidences("Black holes")
    assert result == [0.8, 0.9, 0.7]


def test_update_confidence_calls_execute_write(mock_driver):
    session = _session(mock_driver)
    from db import update_confidence
    update_confidence("Black holes", 0.85)
    session.execute_write.assert_called_once()


def test_create_contradiction_calls_execute_write(mock_driver):
    session = _session(mock_driver)
    from db import create_contradiction, _create_contradiction_tx
    create_contradiction("Black holes", "Event horizon")
    session.execute_write.assert_called_once()
    mock_tx = MagicMock()
    _create_contradiction_tx(mock_tx, "Black holes", "Event horizon")
    cypher = mock_tx.run.call_args[0][0]
    assert "MERGE (a)-[:CONTRADICTS]->(b)" in cypher
    assert "MERGE (b)-[:CONTRADICTS]->(a)" in cypher


def test_get_node_confidence_returns_float(mock_driver):
    session = _session(mock_driver)
    session.execute_read.return_value = 0.85
    from db import get_node_confidence
    assert get_node_confidence("Black holes") == 0.85


def test_get_node_confidence_returns_zero_when_missing(mock_driver):
    session = _session(mock_driver)
    session.execute_read.return_value = None
    from db import get_node_confidence
    assert get_node_confidence("nonexistent") == 0.0


def test_get_reasoning_paths_returns_paths(mock_driver):
    session = _session(mock_driver)
    session.execute_read.return_value = [
        {
            "nodes": ["Black holes", "Event horizon"],
            "relations": ["RELATES_TO"],
            "node_confidences": [0.95, 0.9],
            "node_expansion_scores": [1.2, 0.8],
        }
    ]
    from db import get_reasoning_paths
    result = get_reasoning_paths("Black holes")
    assert len(result) == 1
    assert result[0]["nodes"] == ["Black holes", "Event horizon"]
    assert result[0]["relations"] == ["RELATES_TO"]
    assert result[0]["node_confidences"] == [0.95, 0.9]


def test_get_reasoning_paths_returns_empty_when_no_paths(mock_driver):
    session = _session(mock_driver)
    session.execute_read.return_value = []
    from db import get_reasoning_paths
    result = get_reasoning_paths("Unknown concept")
    assert result == []


def test_get_reasoning_paths_tx_parses_records():
    from db import _get_reasoning_paths_tx
    mock_tx = MagicMock()
    mock_node_a = {"text": "Black holes", "confidence": 0.95, "expansion_score": 1.2}
    mock_node_b = {"text": "Event horizon", "confidence": 0.9, "expansion_score": 0.8}
    mock_rel = MagicMock()
    mock_rel.type = "RELATES_TO"
    mock_tx.run.return_value = [
        {"nodes": [mock_node_a, mock_node_b], "rels": [mock_rel]}
    ]
    result = _get_reasoning_paths_tx(mock_tx, "Black holes")
    assert result[0]["nodes"] == ["Black holes", "Event horizon"]
    assert result[0]["relations"] == ["RELATES_TO"]
    assert result[0]["node_confidences"] == [0.95, 0.9]
    cypher = mock_tx.run.call_args[0][0]
    assert "MATCH path =" in cypher
    assert "LIMIT" in cypher
    assert "WHERE b <> a" in cypher
    assert "ORDER BY" in cypher
