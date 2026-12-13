from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import Settings, settings
from backend.app.core.rate_limit import limiter
from backend.app.main import app
from backend.app.routes.admin import sanitize_csv_cell


client = TestClient(app)


@pytest.fixture
def rate_limiting(monkeypatch):
    limiter.reset()
    monkeypatch.setattr(settings, "rate_limit_enabled", True)
    yield
    limiter.reset()


def test_login_is_rate_limited(rate_limiting):
    payload = {"username": "agent", "password": "mauvais"}

    statuses = [
        client.post("/admin/login", json=payload).status_code
        for _ in range(11)
    ]

    assert statuses[:10] == [401] * 10
    assert statuses[10] == 429


def test_rate_limit_returns_retry_after(rate_limiting):
    payload = {"username": "agent", "password": "mauvais"}

    for _ in range(10):
        client.post("/admin/login", json=payload)

    response = client.post("/admin/login", json=payload)

    assert response.status_code == 429
    assert int(response.headers["Retry-After"]) >= 1


@pytest.mark.parametrize(
    "value",
    ["=HYPERLINK(\"http://x\")", "+1+1", "-2", "@SUM(A1)", "\tx"],
)
def test_csv_formula_cells_are_neutralized(value):
    assert sanitize_csv_cell(value) == "'" + value


@pytest.mark.parametrize(
    "value",
    ["NARSA-2026-0001", "Retard carte grise", "", "12"],
)
def test_csv_plain_cells_are_unchanged(value):
    assert sanitize_csv_cell(value) == value


def _settings(monkeypatch, password, secret, allow="false"):
    monkeypatch.setenv("ADMIN_PASSWORD", password)
    monkeypatch.setenv("ADMIN_SECRET", secret)
    monkeypatch.setenv("ALLOW_INSECURE_DEFAULTS", allow)
    return Settings()


def test_default_admin_credentials_refuse_startup(monkeypatch):
    weak = _settings(monkeypatch, "narsa2026", "narsa-secret-local")

    with pytest.raises(RuntimeError, match="ADMIN_PASSWORD"):
        weak.check_security()


def test_short_secret_refuses_startup(monkeypatch):
    weak = _settings(monkeypatch, "un-mot-de-passe-solide", "court")

    with pytest.raises(RuntimeError, match="ADMIN_SECRET"):
        weak.check_security()


def test_strong_admin_settings_start(monkeypatch):
    strong = _settings(
        monkeypatch,
        "un-mot-de-passe-solide",
        "x" * 48,
    )

    strong.check_security()


def test_insecure_defaults_can_be_allowed_for_dev(monkeypatch):
    dev = _settings(
        monkeypatch,
        "narsa2026",
        "narsa-secret-local",
        allow="true",
    )

    dev.check_security()
