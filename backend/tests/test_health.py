"""Tests for the health-check endpoint."""

from fastapi.testclient import TestClient
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.api.v1 import health as health_module


def test_health_check_ok(client: TestClient) -> None:
    """GET /health returns 200 and reports connected database and loaded CV model."""
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["database"] == "connected"
    assert payload["vision_model"] == "loaded"
    assert payload["vision_model_version"] == "mobilenet_v3_large_v2"
    assert payload["service"] == "FreshGuard AI"


def test_health_check_degraded_when_db_fails(
    client: TestClient,
    monkeypatch: object,
) -> None:
    """GET /health returns 503 when database connectivity check fails."""

    def fail_db_check(_db: Session) -> bool:
        return False

    monkeypatch.setattr(health_module, "check_database_connection", fail_db_check)
    response = client.get("/health")
    assert response.status_code == 503
    payload = response.json()
    assert payload["status"] == "degraded"
    assert payload["database"] == "disconnected"


def test_check_database_connection_handles_sqlalchemy_error(
    db_session: Session,
    monkeypatch: object,
) -> None:
    """check_database_connection returns False instead of raising on SQLAlchemyError."""
    from app.db.session import check_database_connection

    def raise_error(*_args: object, **_kwargs: object) -> None:
        raise SQLAlchemyError("connection failed")

    monkeypatch.setattr(db_session, "execute", raise_error)
    assert check_database_connection(db_session) is False
