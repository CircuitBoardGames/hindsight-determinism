"""The claude-code provider runs at most one CLI at a time, process-wide.

Each attempt spawns a local `claude` CLI (~0.3-0.8 GB). As the failover member behind an
exhausted primary, every chain fell over to it at once and the CLIs stacked until the
service was OOM-killed at its MemoryMax. Concurrent calls must queue for one CLI slot instead.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest


class _FakeOptions:
    """Stand-in for ClaudeAgentOptions: keeps whatever the provider passes."""

    def __init__(self, **kwargs: Any) -> None:
        self.__dict__.update(kwargs)


class _FakeAssistantMessage:
    def __init__(self, content: list[Any]) -> None:
        self.content = content
        self.usage = None


class _FakeTextBlock:
    def __init__(self, text: str) -> None:
        self.text = text


class _FakeResultMessage:
    def __init__(self, subtype: str, is_error: bool, result: str | None) -> None:
        self.subtype = subtype
        self.is_error = is_error
        self.result = result
        self.usage = None


class _Gauge:
    def __init__(self) -> None:
        self.live = 0
        self.peak = 0

    async def hold(self) -> None:
        self.live += 1
        self.peak = max(self.peak, self.live)
        await asyncio.sleep(0.02)
        self.live -= 1


def _fake_sdk(monkeypatch, query) -> None:
    import claude_agent_sdk

    monkeypatch.setattr(claude_agent_sdk, "ClaudeAgentOptions", _FakeOptions)
    monkeypatch.setattr(claude_agent_sdk, "AssistantMessage", _FakeAssistantMessage)
    monkeypatch.setattr(claude_agent_sdk, "TextBlock", _FakeTextBlock)
    monkeypatch.setattr(claude_agent_sdk, "ResultMessage", _FakeResultMessage)
    monkeypatch.setattr(claude_agent_sdk, "query", query)


def _provider():
    from hindsight_api.engine.providers.claude_code_llm import ClaudeCodeLLM

    return ClaudeCodeLLM(
        provider="claude-code", api_key="", base_url="", model="claude-haiku-4-5", reasoning_effort="low"
    )


def _call(provider, scope: str = "test"):
    return provider.call(messages=[{"role": "user", "content": "hi"}], max_retries=0, scope=scope)


@pytest.mark.asyncio
async def test_concurrent_calls_run_one_cli_at_a_time(monkeypatch):
    gauge = _Gauge()

    async def fake_query(prompt: str, options: _FakeOptions):
        await gauge.hold()
        yield _FakeAssistantMessage(content=[_FakeTextBlock(text="ok")])
        yield _FakeResultMessage(subtype="success", is_error=False, result="ok")

    _fake_sdk(monkeypatch, fake_query)
    provider = _provider()

    results = await asyncio.wait_for(asyncio.gather(*(_call(provider, "retain_extract_facts") for _ in range(7))), 10)

    assert len(results) == 7
    assert gauge.peak == 1


@pytest.mark.asyncio
async def test_failed_attempt_frees_the_slot(monkeypatch):
    """PASSES ON BASE: base has no slot to leak; this guards the release on the error path."""
    gauge = _Gauge()
    fail_first = [True]

    async def fake_query(prompt: str, options: _FakeOptions):
        await gauge.hold()
        if fail_first:
            fail_first.pop()
            raise RuntimeError("CLI died")
        yield _FakeAssistantMessage(content=[_FakeTextBlock(text="ok")])
        yield _FakeResultMessage(subtype="success", is_error=False, result="ok")

    _fake_sdk(monkeypatch, fake_query)
    provider = _provider()

    with pytest.raises(RuntimeError):
        await _call(provider)
    result = await asyncio.wait_for(_call(provider), timeout=5)

    assert result.content == "ok"


@pytest.mark.asyncio
async def test_cli_torn_down_before_the_slot_frees(monkeypatch):
    """An error result raised mid-stream (the quota case) must not free the slot while
    the CLI is still being torn down: a bare `async for` leaves query() unclosed."""
    gauge = _Gauge()
    errors = [True]

    async def fake_query(prompt: str, options: _FakeOptions):
        gauge.live += 1
        gauge.peak = max(gauge.peak, gauge.live)
        try:
            if errors:
                errors.pop()
                yield _FakeResultMessage(subtype="success", is_error=True, result="API Error: 500")
            yield _FakeAssistantMessage(content=[_FakeTextBlock(text="ok")])
            yield _FakeResultMessage(subtype="success", is_error=False, result="ok")
        finally:
            await asyncio.sleep(0.05)  # the CLI's terminate/wait
            gauge.live -= 1

    _fake_sdk(monkeypatch, fake_query)
    provider = _provider()

    results = await asyncio.wait_for(
        asyncio.gather(_call(provider), _call(provider), return_exceptions=True), timeout=5
    )

    assert sum(isinstance(r, RuntimeError) for r in results) == 1
    assert gauge.peak == 1
