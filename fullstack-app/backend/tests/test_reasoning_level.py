import json

import pytest
from fastapi.testclient import TestClient

import app.services.report_service as report_service
from app.core.config import build_api_config
from app.core.security import require_auth
from app.main import app

COMPANY = {
    "company_name": "Acme",
    "country": "Finland",
    "consultation_date": "01-01-2025",
    "experts": "Expert A",
    "customer_manager": "Manager B",
    "consultation_type": "Regular",
}


@pytest.fixture
def api(monkeypatch):
    """Client with auth bypassed and the orchestrator stubbed; yields captured configs."""
    configs = []

    class StubOrchestrator:
        def process_transcript(self, **_):
            return {"status": "success"}

        process_recording = process_transcript

    def stub_get_orchestrator(api_config, *_):
        configs.append(api_config)
        return StubOrchestrator()

    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setattr(report_service, "get_orchestrator", stub_get_orchestrator)
    app.dependency_overrides[require_auth] = lambda: "tester"
    yield TestClient(app), configs
    app.dependency_overrides.pop(require_auth, None)


def post(client, route, **fields):
    if route == "transcript":
        body = {"transcript": "Hello", "company_data": COMPANY, "use_azure": False, **fields}
        return client.post("/reports/from-transcript", json=body)
    data = {"company_data": json.dumps(COMPANY), "use_azure": "false", **fields}
    return client.post(
        "/reports/from-recording", data=data, files={"file": ("a.mp3", b"x", "audio/mpeg")}
    )


@pytest.mark.parametrize("use_azure", [True, False])
def test_config_defaults_to_medium(use_azure):
    config = build_api_config(use_azure)
    assert config["reasoning_effort"] == "medium"
    assert "temperature" not in config


@pytest.mark.parametrize("route", ["transcript", "recording"])
def test_level_reaches_config(api, route):
    client, configs = api
    assert post(client, route).status_code == 200
    assert post(client, route, reasoning_level="xhigh").status_code == 200
    assert [c["reasoning_effort"] for c in configs] == ["medium", "xhigh"]


@pytest.mark.parametrize("route", ["transcript", "recording"])
def test_unsupported_level_is_rejected(api, route):
    client, configs = api
    assert post(client, route, reasoning_level="extreme").status_code == 422
    assert configs == []
