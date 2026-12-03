"""Tests for produce batch registration, retrieval, and initial schema tables."""

from fastapi.testclient import TestClient
from sqlalchemy import inspect, select
from sqlalchemy.orm import Session

from app.models.batch_event import BatchEvent


def test_initial_tables_exist(db_session: Session) -> None:
    """Verify produce_batches, batch_events, and inspections tables are created."""
    inspector = inspect(db_session.get_bind())
    table_names = set(inspector.get_table_names())
    assert {"produce_batches", "batch_events", "inspections"}.issubset(table_names)


def test_register_and_retrieve_batches(client: TestClient, db_session: Session) -> None:
    """Register a produce batch and verify it appears in batch listing and event log."""
    payload = {
        "batch_code": "FG-2026-0001",
        "produce_type": "Tomato",
        "variety": "Roma",
        "origin_location": "Salinas Valley Farm #4",
        "quantity_kg": 250.5,
        "harvested_at": "2026-11-30T06:00:00Z",
        "notes": "Harvested before sunrise",
        "actor": "intake-operator-01",
    }

    create_resp = client.post("/api/v1/batches", json=payload)
    assert create_resp.status_code == 201
    created = create_resp.json()
    assert created["batch_code"] == "FG-2026-0001"
    assert created["produce_type"] == "Tomato"
    assert created["variety"] == "Roma"
    assert created["quantity_kg"] == 250.5
    assert created["status"] == "REGISTERED"
    assert "id" in created

    # Verify initial REGISTERED event was recorded automatically
    events = list(db_session.scalars(select(BatchEvent)).all())
    assert len(events) == 1
    assert str(events[0].batch_id) == created["id"]
    assert events[0].event_type == "REGISTERED"
    assert events[0].actor == "intake-operator-01"

    # Retrieve all registered batches
    list_resp = client.get("/api/v1/batches")
    assert list_resp.status_code == 200
    body = list_resp.json()
    assert body["total"] == 1
    assert len(body["items"]) == 1
    assert body["items"][0]["batch_code"] == "FG-2026-0001"


def test_duplicate_batch_code_returns_conflict(client: TestClient) -> None:
    """Registering a batch with an existing batch_code returns HTTP 409."""
    payload = {
        "batch_code": "FG-2026-DUP",
        "produce_type": "Banana",
        "origin_location": "Davao Packing House",
        "quantity_kg": 120.0,
        "harvested_at": "2026-11-30T05:00:00Z",
    }

    first = client.post("/api/v1/batches", json=payload)
    assert first.status_code == 201

    second = client.post("/api/v1/batches", json=payload)
    assert second.status_code == 409


def test_register_batch_rejects_non_positive_quantity(client: TestClient) -> None:
    """Registering a batch with quantity_kg <= 0 fails schema validation (HTTP 422)."""
    payload = {
        "batch_code": "FG-2026-BADQTY",
        "produce_type": "Spinach",
        "origin_location": "Greenhouse B",
        "quantity_kg": 0,
        "harvested_at": "2026-11-30T05:00:00Z",
    }
    response = client.post("/api/v1/batches", json=payload)
    assert response.status_code == 422


def test_filter_batches_by_produce_type(client: TestClient) -> None:
    """GET /api/v1/batches supports filtering by produce_type."""
    batches = [
        {
            "batch_code": "FG-TOM-01",
            "produce_type": "Tomato",
            "origin_location": "Farm A",
            "quantity_kg": 100.0,
            "harvested_at": "2026-11-30T04:00:00Z",
        },
        {
            "batch_code": "FG-APP-01",
            "produce_type": "Apple",
            "origin_location": "Orchard B",
            "quantity_kg": 300.0,
            "harvested_at": "2026-11-30T04:30:00Z",
        },
    ]
    for item in batches:
        assert client.post("/api/v1/batches", json=item).status_code == 201

    filtered = client.get("/api/v1/batches", params={"produce_type": "apple"})
    assert filtered.status_code == 200
    data = filtered.json()
    assert data["total"] == 1
    assert data["items"][0]["batch_code"] == "FG-APP-01"
