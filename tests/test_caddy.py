import socket
import httpx
import pytest


CADDY_URL = "http://localhost"
DIRECT_API_HOST = "127.0.0.1"
DIRECT_API_PORT = 8000


def test_caddy_routes_root_and_injects_headers():
    """Verify port 80 forwards to FastAPI and attaches proxy headers."""
    response = httpx.get(f"{CADDY_URL}/", timeout=5.0)

    assert response.status_code == 200
    assert "Caddy" in response.headers.get("via", "")

    data = response.json()
    assert data["message"] == "server running"
    assert data["routed_by_caddy"] is True
    assert data.get("forwarded_for") is not None


def test_caddy_forwards_openapi_docs():
    """Verify sub-paths like /docs and /openapi.json pass through cleanly."""
    response = httpx.get(f"{CADDY_URL}/openapi.json", timeout=5.0)

    assert response.status_code == 200
    assert "openapi" in response.json()


def test_caddy_forwards_post_requests():
    """Verify POST validation reaches FastAPI (422 on empty body proves routing works)."""
    response = httpx.post(f"{CADDY_URL}/chat/rag", json={}, timeout=5.0)

    assert response.status_code == 422


def test_direct_port_8000_is_blocked():
    """Verify nobody can bypass Caddy by hitting port 8000 directly."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(2.0)
        result = sock.connect_ex((DIRECT_API_HOST, DIRECT_API_PORT))

    # Non-zero result means connection was refused/blocked (expected when using expose: 8000)
    assert result != 0, "Security warning: Port 8000 is publicly open! Replace ports with expose: 8000."
