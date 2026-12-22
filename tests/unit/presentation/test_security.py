"""Tests for the HTTP security middleware."""

import base64

import pytest

pytest.importorskip("gradio")
pytest.importorskip("httpx")

from fastapi import FastAPI
from fastapi.testclient import TestClient

from promptmill.presentation.security import MAX_BODY_BYTES, RESPONSE_HEADERS, SecurityMiddleware

PASSWORD = "pässword:with colon"


def _client(password: str | None = None, allowed_hosts: tuple[str, ...] = ()) -> TestClient:
    app = FastAPI()

    @app.get("/health")
    def health() -> str:
        return "ok"

    @app.get("/page")
    def page() -> str:
        return "ok"

    @app.post("/act")
    def act() -> str:
        return "ok"

    app.add_middleware(SecurityMiddleware, password=password, allowed_hosts=allowed_hosts)
    return TestClient(app, base_url="http://mill.example:7610")


def _basic(password: str) -> dict[str, str]:
    token = base64.b64encode(f"anyone:{password}".encode()).decode()
    return {"Authorization": f"Basic {token}"}


class TestPassword:
    """Tests for the shared password."""

    def test_open_without_password(self) -> None:
        assert _client().get("/page").status_code == 200

    def test_challenge_without_credentials(self) -> None:
        response = _client(PASSWORD).get("/page")

        assert response.status_code == 401
        assert response.headers["www-authenticate"].startswith("Basic ")
        assert response.headers["x-content-type-options"] == "nosniff"

    def test_basic_accepts_any_user(self) -> None:
        assert _client(PASSWORD).get("/page", headers=_basic(PASSWORD)).status_code == 200

    def test_bearer(self) -> None:
        headers = {"Authorization": b"Bearer " + PASSWORD.encode()}
        assert _client(PASSWORD).get("/page", headers=headers).status_code == 200

    @pytest.mark.parametrize(
        "value",
        ["Bearer wrong", "Bearer", "Basic", "Basic %%%", "Basic YQ==", "Digest x", ""],
    )
    def test_bad_credentials(self, value: str) -> None:
        response = _client(PASSWORD).get("/page", headers={"Authorization": value})
        assert response.status_code == 401

    def test_health_stays_public(self) -> None:
        assert _client(PASSWORD, ("other.example",)).get("/health").status_code == 200


class TestCrossSite:
    """Tests for blocking requests that another website triggers."""

    @pytest.mark.parametrize(
        ("headers", "status"),
        [
            ({}, 200),
            ({"Sec-Fetch-Site": "same-origin"}, 200),
            ({"Sec-Fetch-Site": "none"}, 200),
            ({"Sec-Fetch-Site": "cross-site"}, 403),
            ({"Origin": "http://mill.example:7610"}, 200),
            ({"Origin": "https://evil.example"}, 403),
            ({"Origin": "null"}, 403),
            ({"Origin": "https://pub.example", "X-Forwarded-Host": "pub.example"}, 200),
        ],
    )
    def test_post(self, headers: dict[str, str], status: int) -> None:
        assert _client().post("/act", headers=headers).status_code == status

    def test_links_from_other_sites_work(self) -> None:
        response = _client().get("/page", headers={"Sec-Fetch-Site": "cross-site"})
        assert response.status_code == 200


class TestHosts:
    """Tests for the host allowlist."""

    @pytest.mark.parametrize(
        ("host", "status"),
        [
            ("mill.example", 200),
            ("MILL.example:7610", 200),
            ("localhost:7610", 200),
            ("[::1]:7610", 200),
            ("evil.example", 400),
            ("[broken", 400),
        ],
    )
    def test_allowlist(self, host: str, status: int) -> None:
        client = _client(allowed_hosts=("mill.example",))
        assert client.get("/page", headers={"Host": host}).status_code == status


class TestBody:
    """Tests for the request size limit."""

    def test_too_large(self) -> None:
        assert _client().post("/act", content=b"x" * (MAX_BODY_BYTES + 1)).status_code == 413

    def test_undeclared_length(self) -> None:
        assert _client().post("/act", content=iter([b"x"])).status_code == 411

    def test_invalid_length(self) -> None:
        assert _client().post("/act", headers={"Content-Length": "-1"}).status_code == 400


def test_headers_on_normal_responses() -> None:
    response = _client().get("/page")
    for name, value in RESPONSE_HEADERS.items():
        assert response.headers[name] == value
