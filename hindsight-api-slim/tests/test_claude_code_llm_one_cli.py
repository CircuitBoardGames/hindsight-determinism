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


@pytest.fixture(autouse=True)
def _a_slot_of_its_own(monkeypatch):
    """The slot is process-wide: a test that failed holding it would stall every test after it."""
    from hindsight_api._cross_loop import CrossLoopSemaphore
    from hindsight_api.engine.providers import claude_code_llm

    monkeypatch.setattr(claude_code_llm, "_CLI_SLOTS", CrossLoopSemaphore(1))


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


def _first_call_holds_the_cli(release: asyncio.Event, started: asyncio.Event):
    """A fake query() whose first call holds the CLI until released; later calls answer at once."""
    first = [True]

    async def fake_query(prompt: str, options: _FakeOptions):
        if first:
            first.pop()
            started.set()
            await release.wait()
        yield _FakeAssistantMessage(content=[_FakeTextBlock(text="ok")])
        yield _FakeResultMessage(subtype="success", is_error=False, result="ok")

    return fake_query


@pytest.mark.asyncio
async def test_a_call_queued_for_the_cli_holds_no_permit(monkeypatch):
    """The per-attempt permits are taken once the CLI slot is in hand, not while queued for it:
    a burst of failovers must not park every global permit behind one CLI."""
    from contextlib import asynccontextmanager

    release, started = asyncio.Event(), asyncio.Event()
    _fake_sdk(monkeypatch, _first_call_holds_the_cli(release, started))
    provider = _provider()
    holding = [0]

    @asynccontextmanager
    async def permits():
        holding[0] += 1
        try:
            yield
        finally:
            holding[0] -= 1

    def call():
        return provider.call(
            messages=[{"role": "user", "content": "hi"}], max_retries=0, scope="test", attempt_context=permits
        )

    running = asyncio.create_task(call())
    await asyncio.wait_for(started.wait(), 5)
    queued = [asyncio.create_task(call()) for _ in range(3)]
    await asyncio.sleep(0.1)  # long enough for the three to reach the slot's queue

    held_while_queued = holding[0]
    release.set()
    results = await asyncio.wait_for(asyncio.gather(running, *queued), 5)

    assert len(results) == 4
    assert held_while_queued == 1  # the running call's own; none for the three queued


@pytest.mark.asyncio
async def test_time_queued_for_the_cli_is_kept_out_of_an_opted_in_time_limit(monkeypatch):
    """Queued behind another call's CLI is queued for capacity, like a permit (#6140): a limit
    that excludes permit wait is not charged for it, and the trace reports it as queue wait."""
    from hindsight_api.engine.llm_trace import LLMQueueWait, reset_queue_wait_sink, set_queue_wait_sink
    from hindsight_api.engine.permit_wait import excluding_permit_wait

    release, started = asyncio.Event(), asyncio.Event()
    _fake_sdk(monkeypatch, _first_call_holds_the_cli(release, started))
    provider = _provider()

    running = asyncio.create_task(_call(provider))
    await asyncio.wait_for(started.wait(), 5)
    asyncio.get_running_loop().call_later(1.0, release.set)  # the queue outlasts the 0.5 s limit

    waited = LLMQueueWait()
    token = set_queue_wait_sink(waited)
    try:
        async with asyncio.timeout(0.5) as limit:
            with excluding_permit_wait(limit, max_wait=5.0):
                result = await _call(provider)
    finally:
        reset_queue_wait_sink(token)
    await asyncio.wait_for(running, 5)

    assert result.content == "ok"
    assert waited.seconds >= 0.8


@pytest.mark.asyncio
async def test_a_plain_time_limit_still_counts_the_cli_queue(monkeypatch):
    """PASSES ON BASE: the control for the test above. Only a limit that opted in is held."""
    release, started = asyncio.Event(), asyncio.Event()
    _fake_sdk(monkeypatch, _first_call_holds_the_cli(release, started))
    provider = _provider()

    running = asyncio.create_task(_call(provider))
    await asyncio.wait_for(started.wait(), 5)
    asyncio.get_running_loop().call_later(1.0, release.set)

    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.5):
            await _call(provider)
    await asyncio.wait_for(running, 5)


@pytest.mark.asyncio
async def test_banks_take_turns_in_the_cli_queue(monkeypatch):
    """One bank's burst must not make another bank's single call wait for all of it (#6727):
    with the permits taken after the slot, this queue is the only one a burst lines up in."""
    from hindsight_api.schema_context import _current_bank_id

    release, started = asyncio.Event(), asyncio.Event()
    served: list[str] = []
    first = [True]

    async def fake_query(prompt: str, options: _FakeOptions):
        if first:
            first.pop()
            started.set()
            await release.wait()
        else:
            served.append(prompt)
        yield _FakeAssistantMessage(content=[_FakeTextBlock(text="ok")])
        yield _FakeResultMessage(subtype="success", is_error=False, result="ok")

    _fake_sdk(monkeypatch, fake_query)
    provider = _provider()

    async def call(bank: str, label: str):
        _current_bank_id.set(bank)  # a task's own context: gone with the task
        return await provider.call(messages=[{"role": "user", "content": label}], max_retries=0, scope="test")

    running = asyncio.create_task(call("bank-a", "a0"))
    await asyncio.wait_for(started.wait(), 5)
    queued = [asyncio.create_task(call("bank-a", label)) for label in ("a1", "a2", "a3")]
    queued.append(asyncio.create_task(call("bank-b", "b1")))
    await asyncio.sleep(0.1)  # all four are in the queue, in that order

    release.set()
    await asyncio.wait_for(asyncio.gather(running, *queued), 5)

    assert served == ["a1", "b1", "a2", "a3"]


@pytest.mark.asyncio
async def test_a_retry_queued_for_the_cli_is_stamped_queued(monkeypatch):
    """A retry reaches the queue stamped `attempt=N`, which reads as a request in flight: a refresh
    cut off there would pause automatic refresh. Queued, its stage says so."""
    from hindsight_api.worker.stage import StageHolder, bind_holder

    release, started = asyncio.Event(), asyncio.Event()
    _fake_sdk(monkeypatch, _first_call_holds_the_cli(release, started))
    provider = _provider()
    holder = StageHolder(stage="llm.claude_code.test.attempt=1/4")

    async def retry():
        bind_holder(holder)
        return await _call(provider)

    running = asyncio.create_task(_call(provider))
    await asyncio.wait_for(started.wait(), 5)
    queued = asyncio.create_task(retry())
    await asyncio.sleep(0.1)

    stage_while_queued = holder.stage
    release.set()
    await asyncio.wait_for(asyncio.gather(running, queued), 5)

    assert stage_while_queued == "llm.claude_code.test.attempt=1/4.queued"
    assert holder.stage == "llm.claude_code.test.attempt=1/1"  # in flight again once the slot is held


@pytest.mark.asyncio
async def test_the_cli_holder_asks_for_its_permits_as_a_live_request(monkeypatch):
    """A background waiter gets a permit only when no live request is queued. Holding the one
    CLI while waiting like that, it would keep every live claude-code call behind it."""
    from contextlib import asynccontextmanager

    from hindsight_api.worker.background import in_background_task, mark_background_task

    seen: dict[str, bool] = {}

    async def fake_query(prompt: str, options: _FakeOptions):
        seen["running the CLI"] = in_background_task()
        yield _FakeAssistantMessage(content=[_FakeTextBlock(text="ok")])
        yield _FakeResultMessage(subtype="success", is_error=False, result="ok")

    @asynccontextmanager
    async def permits():
        seen["asking for permits"] = in_background_task()
        yield

    _fake_sdk(monkeypatch, fake_query)
    provider = _provider()

    async def background_call():
        mark_background_task()
        result = await provider.call(
            messages=[{"role": "user", "content": "hi"}], max_retries=0, scope="test", attempt_context=permits
        )
        seen["afterwards"] = in_background_task()
        return result

    await asyncio.wait_for(asyncio.create_task(background_call()), 5)

    assert seen == {"asking for permits": False, "running the CLI": True, "afterwards": True}


@pytest.mark.asyncio
async def test_a_call_cancelled_waiting_for_its_permits_frees_the_cli(monkeypatch):
    """PASSES ON BASE, where nothing held the slot there. The slot is now held while the permits
    are waited for: a call cut off there must not keep it."""
    from contextlib import asynccontextmanager

    async def fake_query(prompt: str, options: _FakeOptions):
        yield _FakeAssistantMessage(content=[_FakeTextBlock(text="ok")])
        yield _FakeResultMessage(subtype="success", is_error=False, result="ok")

    waiting = asyncio.Event()

    @asynccontextmanager
    async def permits_that_never_come():
        waiting.set()
        await asyncio.Event().wait()
        yield

    _fake_sdk(monkeypatch, fake_query)
    provider = _provider()

    stuck = asyncio.create_task(
        provider.call(
            messages=[{"role": "user", "content": "hi"}],
            max_retries=0,
            scope="test",
            attempt_context=permits_that_never_come,
        )
    )
    await asyncio.wait_for(waiting.wait(), 5)
    stuck.cancel()
    with pytest.raises(asyncio.CancelledError):
        await stuck

    result = await asyncio.wait_for(_call(provider), 5)

    assert result.content == "ok"
