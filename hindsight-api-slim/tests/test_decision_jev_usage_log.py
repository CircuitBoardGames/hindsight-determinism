"""Every System One reply logs its usage block as one ``[JEV USAGE]`` line (fork).

DecisionUsage keeps only token counts; the cost and id come from the raw reply, and on this
box that line is the only per-call record of what recall spends on the shared key.
"""

from __future__ import annotations

import logging

import pytest

from hindsight_api.engine.decision_model import DecisionModel, DecisionQuestion


def _model() -> DecisionModel:
    return DecisionModel(
        provider="typesafe",
        api_key="k",
        model="jev-latest",
        base_url="http://127.0.0.1:9",
        timeout=1.0,
        max_concurrent=1,
        max_request_tokens=26_000,
    )


@pytest.mark.asyncio
async def test_a_reply_logs_its_tokens_cost_and_id(caplog):
    model = _model()

    async def post(path, body, headers):
        return {
            "id": "gen-1",
            "answers": {"depth": {"score": 1.0}},
            "usage": {"input_tokens": 120, "output_tokens": 7, "cost": 0.00042},
        }

    model._post = post  # type: ignore[method-assign]
    question = DecisionQuestion(type="score", instructions="how deep?", criteria=["one", "two"])
    with caplog.at_level(logging.INFO, logger="hindsight_api.engine.decision_model"):
        await model._ask_once("state", {"depth": question})

    lines = [r.getMessage() for r in caplog.records if "[JEV USAGE]" in r.getMessage()]
    assert lines == ["[JEV USAGE] kind=depth input_tokens=120 output_tokens=7 cost=0.00042 id=gen-1 bank=None"]


@pytest.mark.asyncio
async def test_a_reply_without_usage_still_answers(caplog):
    model = _model()

    async def post(path, body, headers):
        return {"answers": {"depth": {"score": 1.0}}}

    model._post = post  # type: ignore[method-assign]
    question = DecisionQuestion(type="score", instructions="how deep?", criteria=["one", "two"])
    answer = await model._ask_once("state", {"depth": question})
    assert answer.answers["depth"].score == 1.0


@pytest.mark.asyncio
async def test_a_logging_failure_never_breaks_the_reply(monkeypatch):
    """The usage line is bookkeeping: recall must get its answer even when writing it raises."""
    from hindsight_api.engine import decision_model

    model = _model()

    async def post(path, body, headers):
        return {"id": "gen-1", "answers": {"depth": {"score": 1.0}}, "usage": {"input_tokens": 120}}

    def broken(*_args, **_kwargs):
        raise OSError("log sink gone")

    model._post = post  # type: ignore[method-assign]
    monkeypatch.setattr(decision_model.logger, "info", broken)
    question = DecisionQuestion(type="score", instructions="how deep?", criteria=["one", "two"])
    answer = await model._ask_once("state", {"depth": question})
    assert answer.answers["depth"].score == 1.0
