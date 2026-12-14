import json
from types import SimpleNamespace

import httpx
import pytest
from openai import RateLimitError

import app.agents.report_agent as report_agent
import app.agents.verification_agent as verification_agent
import app.formatting.formatter as formatter
import app.orchestrators.sdk_orchestrator as sdk_orchestrator
from app.core.config import build_api_config
from app.services.orchestrator import get_orchestrator

GOOD_REVIEW = json.dumps(
    {"score": 9.0, "issues": [], "suggestions": [], "summary": "Fine", "strengths": []}
)


def rate_limit_error(code="rate_limit_exceeded"):
    response = httpx.Response(429, request=httpx.Request("POST", "https://example.test"))
    return RateLimitError("too many requests", response=response, body={"code": code})


@pytest.fixture
def reviewer(monkeypatch):
    """Scripted reviewer: each call pops the next exception or answer."""
    state = SimpleNamespace(script=[], calls=0, waits=[])

    def create(**_):
        state.calls += 1
        step = state.script.pop(0)
        if isinstance(step, Exception):
            raise step
        message = SimpleNamespace(content=step)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(verification_agent, "AzureOpenAI", lambda **_: client)
    monkeypatch.setattr(verification_agent.time, "sleep", state.waits.append)
    return state


def review(round_number=1):
    return verification_agent.verify_report_content(
        "Report", "Transcript", round_number=round_number, api_config=build_api_config(True)
    )


def test_rate_limited_review_waits_and_recovers(reviewer):
    reviewer.script = [rate_limit_error(), rate_limit_error(), GOOD_REVIEW]
    result = review()
    assert result.status == "completed"
    assert result.score is not None
    assert reviewer.waits == [15, 30]


@pytest.mark.parametrize("round_number", [1, 2, 5])
def test_failed_review_has_no_score(reviewer, round_number):
    reviewer.script = [rate_limit_error() for _ in range(4)]
    result = review(round_number)
    assert (result.status, result.score, result.needs_revision) == ("failed", None, False)
    assert reviewer.calls == 4


def test_no_waiting_when_out_of_credit(reviewer):
    reviewer.script = [rate_limit_error("insufficient_quota")]
    assert review().status == "failed"
    assert reviewer.waits == []


def test_unreadable_review_is_a_failure(reviewer):
    reviewer.script = ["not json"]
    assert review().status == "failed"


@pytest.mark.parametrize("use_langgraph", [True, False])
def test_report_is_kept_when_review_fails(reviewer, monkeypatch, tmp_path, use_langgraph):
    reviewer.script = [rate_limit_error() for _ in range(4)]
    draft = lambda *_, **__: SimpleNamespace(report_content="Draft", summary="", status="completed")
    monkeypatch.setattr(report_agent, "generate_report_content", draft)
    monkeypatch.setattr(sdk_orchestrator, "generate_report_content", draft)
    monkeypatch.setattr(formatter, "create_word_doc", lambda *_: None)

    results = get_orchestrator(build_api_config(True), 3, use_langgraph).process_transcript(
        transcript="Transcript",
        output_dir=str(tmp_path),
        company_data={"company_name": "Acme"},
        meeting_notes="",
        additional_instructions="",
    )

    assert results["final_report_content"] == "Draft"
    assert len(results["verification_history"]) == 1
    assert results["verification_history"][0]["status"] == "failed"
    assert results["verification_history"][0]["score"] is None
