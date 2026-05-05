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
