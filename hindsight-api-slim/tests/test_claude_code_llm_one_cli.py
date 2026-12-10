"""The claude-code provider runs at most one CLI at a time, process-wide.

Each attempt spawns a local `claude` CLI (~0.3-0.8 GB). As the failover member behind an
exhausted primary, every chain fell over to it at once and the CLIs stacked until the
service was OOM-killed at its MemoryMax. Concurrent calls, through both call() and
call_with_tools(), must queue for one CLI slot instead.
"""

from __future__ import annotations

import asyncio

import pytest

from tests.test_claude_code_llm_tool_round import (
    _RECALL_TOOL,
    _FakeAssistantMessage,
    _FakeOptions,
    _FakeResultMessage,
    _FakeTextBlock,
    _install_fake_sdk,
    _instantiate_provider,
)


class _Gauge:
    def __init__(self) -> None:
        self.live = 0
        self.peak = 0

    async def hold(self) -> None:
        self.live += 1
        self.peak = max(self.peak, self.live)
        await asyncio.sleep(0.02)
        self.live -= 1


def _fake_sdk(monkeypatch, gauge: _Gauge, fail_first: list[bool] | None = None) -> None:
    import claude_agent_sdk

    async def fake_query(prompt: str, options: _FakeOptions):
        await gauge.hold()
        if fail_first:
            fail_first.pop()
            raise RuntimeError("CLI died")
        yield _FakeAssistantMessage(content=[_FakeTextBlock(text="ok")])
        yield _FakeResultMessage(subtype="success", is_error=False, result="ok")

    class _FakeClient:
        def __init__(self, options: _FakeOptions) -> None:
            pass

        async def __aenter__(self):
            await gauge.hold()
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def query(self, prompt: str) -> None:
            return None

        async def receive_response(self):
            yield _FakeAssistantMessage(content=[_FakeTextBlock(text="ok")])
            yield _FakeResultMessage(subtype="success", is_error=False, result="done")

    _install_fake_sdk(monkeypatch, _FakeClient)
    monkeypatch.setattr(claude_agent_sdk, "query", fake_query)


@pytest.mark.asyncio
async def test_concurrent_calls_run_one_cli_at_a_time(monkeypatch):
    gauge = _Gauge()
    _fake_sdk(monkeypatch, gauge)
    provider = _instantiate_provider()

    plain = [
        provider.call(messages=[{"role": "user", "content": "hi"}], max_retries=0, scope="retain_extract_facts")
        for _ in range(4)
    ]
    tools = [
        provider.call_with_tools(
            messages=[{"role": "user", "content": "answer"}], tools=[_RECALL_TOOL], max_retries=0, scope="reflect"
        )
        for _ in range(3)
    ]
    results = await asyncio.wait_for(asyncio.gather(*plain, *tools), timeout=10)

    assert len(results) == 7
    assert gauge.peak == 1


@pytest.mark.asyncio
async def test_failed_attempt_frees_the_slot(monkeypatch):
    """PASSES ON BASE: base has no slot to leak; this guards the release on the error path."""
    gauge = _Gauge()
    _fake_sdk(monkeypatch, gauge, fail_first=[True])
    provider = _instantiate_provider()

    with pytest.raises(RuntimeError):
        await provider.call(messages=[{"role": "user", "content": "hi"}], max_retries=0, scope="test")
    result = await asyncio.wait_for(
        provider.call(messages=[{"role": "user", "content": "hi"}], max_retries=0, scope="test"), timeout=5
    )

    assert result.content == "ok"
