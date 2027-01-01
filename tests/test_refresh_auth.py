"""Exercise the dashboard refresh routes without a broker, database or AI service."""

from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app
from app.tasks import recommendation_tasks


@pytest.mark.parametrize(
    ("path", "task"),
    [("refresh-news", "generate_market_news"), ("refresh", "generate_recommendations")],
)
@pytest.mark.parametrize(
    ("environment", "key", "header", "status"),
    [
        ("production", "test-key", None, 401),
        ("production", "test-key", "wrong", 401),
        ("production", "", None, 403),
        ("production", "test-key", "test-key", 200),
        ("development", "", None, 200),
    ],
)
def test_refresh_auth(monkeypatch, path, task, environment, key, header, status):
    monkeypatch.setattr(settings, "app_env", environment)
    monkeypatch.setattr(settings, "api_key", key)
    monkeypatch.setattr(settings, "anthropic_api_key", "mock-only")
    enqueue = Mock()
    monkeypatch.setattr(getattr(recommendation_tasks, task), "delay", enqueue)
    # No lifespan context, so the app's database startup probe does not run.
    client = TestClient(app)
    headers = {"X-API-Key": header} if header else {}
    response = client.post(f"/api/recommendations/{path}", headers=headers)
    assert response.status_code == status
    if status == 200:
        assert response.json()["status"] == "queued"
        enqueue.assert_called_once_with()
    else:
        enqueue.assert_not_called()
