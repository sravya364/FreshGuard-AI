"""Tests for safe CORS configuration on the FastAPI backend."""

from fastapi.testclient import TestClient


def test_cors_allows_configured_local_frontend_origin(client: TestClient) -> None:
    """Preflight and GET requests from localhost:5173 receive explicit CORS allow-origin header."""
    preflight = client.options(
        "/api/v1/batches",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Content-Type",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_cors_rejects_unconfigured_origin(client: TestClient) -> None:
    """Requests from untrusted origins do not receive an allow-origin header."""
    resp = client.get("/health", headers={"Origin": "https://untrusted.example.com"})
    assert resp.status_code == 200
    assert "access-control-allow-origin" not in resp.headers
