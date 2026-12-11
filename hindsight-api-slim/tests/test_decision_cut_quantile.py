"""The cut at a quantile of the depth distribution (HINDSIGHT_API_RERANKER_TYPESAFE_CUT_QUANTILE).

The decision model answers the cut question with a probability for every depth. Upstream cuts at
their rounded mean, a typical depth even when the model is torn between "first only" and "first
five"; a quantile cuts at the shallowest depth whose cumulative probability reaches it, so an
unsure answer keeps more.
"""

from __future__ import annotations

import pytest

from hindsight_api.config import HindsightConfig
from hindsight_api.engine.decision_model import DecisionAnswer, DecisionModel

# A torn answer: 60% "first only", the rest spread deeper. Its mean (0.8) rounds to level 1.
TORN = {"0": 0.6, "1": 0.15, "2": 0.1, "3": 0.15, "4": 0.0, "5": 0.0}


def _model(answer: DecisionAnswer, cut_quantile: float | None = None) -> DecisionModel:
    model = DecisionModel(
        provider="typesafe",
        api_key="k",
        model="jev-latest",
        base_url="http://127.0.0.1:9",
        timeout=1.0,
        max_concurrent=1,
        max_request_tokens=26_000,
        cut_quantile=cut_quantile,
    )

    async def ask_one(*_args, **_kwargs):
        return answer

    model._ask_one = ask_one  # type: ignore[method-assign]
    return model


async def _kept(model: DecisionModel) -> int:
    return await model._cut("q", ["a", "b", "c", "d"], [0, 1, 2, 3], 26_000, 12)


@pytest.mark.asyncio
async def test_a_quantile_cut_keeps_deeper_when_the_answer_is_torn():
    """0.8 is first covered at level 2 (0.6 + 0.15 + 0.1), whose depth keeps three."""
    assert await _kept(_model(DecisionAnswer(score=0.8, probabilities=TORN), cut_quantile=0.8)) == 3


@pytest.mark.asyncio
async def test_without_a_quantile_the_rounded_mean_decides():
    """PASSES ON BASE: upstream's own behaviour, kept when the setting is unset."""
    assert await _kept(_model(DecisionAnswer(score=0.8, probabilities=TORN))) == 2


@pytest.mark.asyncio
async def test_a_quantile_falls_back_to_the_mean_when_no_probabilities_come_back():
    assert await _kept(_model(DecisionAnswer(score=0.8), cut_quantile=0.8)) == 2


def test_a_quantile_outside_zero_to_one_is_refused():
    with pytest.raises(ValueError, match="cut_quantile"):
        _model(DecisionAnswer(score=0.8), cut_quantile=1.5)


def test_the_cut_quantile_is_read_from_the_env_and_reaches_the_member(monkeypatch):
    monkeypatch.setenv("HINDSIGHT_API_RERANKER_TYPESAFE_CUT_QUANTILE", "0.8")
    config = HindsightConfig.from_env()
    assert config.reranker_typesafe_cut_quantile == 0.8


def test_the_factory_hands_the_cut_quantile_to_the_decision_engine(monkeypatch):
    """Config to engine, end to end: live sets HINDSIGHT_API_RERANKER_TYPESAFE_CUT_QUANTILE, and if the factory
    stopped passing it on, every other test here stays green while prod falls back to the rounded mean."""
    from hindsight_api.engine.cross_encoder import create_cross_encoder
    from hindsight_api.engine.search.decision_reranker import ListwiseDecisionReranker

    monkeypatch.setenv("HINDSIGHT_API_RERANKER_PROVIDER", "typesafe")
    monkeypatch.setenv("HINDSIGHT_API_RERANKER_TYPESAFE_API_KEY", "test-key")
    monkeypatch.setenv("HINDSIGHT_API_RERANKER_TYPESAFE_CUT_QUANTILE", "0.8")
    monkeypatch.setenv("HINDSIGHT_API_RERANKER_TYPESAFE_PRUNE_CANDIDATES", "true")
    (member,) = HindsightConfig.from_env().reranker_chain()

    encoder = create_cross_encoder(member)

    assert isinstance(encoder, ListwiseDecisionReranker)
    assert encoder.prunes_candidates is True
    assert encoder._client.cut_quantile == 0.8
