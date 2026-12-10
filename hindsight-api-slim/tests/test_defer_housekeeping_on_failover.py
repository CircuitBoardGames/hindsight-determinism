"""Consolidation and mental-model refresh wait while the primary LLM is in backoff.

Measured on a box whose primary (openai-codex) was out of quota: MultiLLMProvider
failed every call over to member 1, claude-code, which spawns a local `claude` CLI
process per call (~30 s at ~40% of a core). In one hour 99 such calls, 63 of them
for background housekeeping (consolidation, refresh_mental_model's reflect / tool
calls / delta ops) that could have waited for the primary.

So while a task's LLM chain has member 0 in quota or rate-limit backoff, the worker
holds automatic "consolidation" and "refresh_mental_model" tasks: they go back to
pending with ``next_retry_at`` at the primary's retry-at, capped at
HINDSIGHT_API_DEFER_HOUSEKEEPING_MAX_SECONDS so a held task re-checks. At the retry-at
the backoff ends by itself and the released task runs. An operation older than
HINDSIGHT_API_DEFER_HOUSEKEEPING_MAX_AGE_SECONDS runs anyway. Work a caller asked for
(``caller_requested`` consolidation, a refresh without the automatic flag), retain and
every other task type run as before; a chain with no failover member is never held.

No Postgres and no LLM: the poller runs the real ``MemoryEngine.execute_task`` on an
engine carrying only the attributes that path touches, against a fake backend that
records the status write — the boundary the poller tests in test_worker.py use.
Members are fakes; member 0 is put into backoff the way production does it, by a
call that raises the provider's quota error.
"""

import logging
import uuid
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from hindsight_api.config import LLMStrategyConfig, clear_config_cache
from hindsight_api.engine.llm_interface import ProviderRateLimitResetError
from hindsight_api.engine.memory_engine import _REFRESH_AUTOMATIC_KEY, MemoryEngine
from hindsight_api.engine.multi_llm import MultiLLMProvider
from hindsight_api.engine.response_models import LLMCallResult, TokenUsage
from hindsight_api.worker import WorkerPoller
from hindsight_api.worker.poller import ClaimedTask

BANK = "bank-housekeeping"
ENV_DEFER_HOUSEKEEPING_ON_FAILOVER = "HINDSIGHT_API_DEFER_HOUSEKEEPING_ON_FAILOVER"
ENV_DEFER_HOUSEKEEPING_MAX_SECONDS = "HINDSIGHT_API_DEFER_HOUSEKEEPING_MAX_SECONDS"
ENV_DEFER_HOUSEKEEPING_MAX_AGE_SECONDS = "HINDSIGHT_API_DEFER_HOUSEKEEPING_MAX_AGE_SECONDS"


@pytest.fixture(autouse=True)
def _fresh_config(monkeypatch):
    """Every test reads the setting from a config built from its own environment."""
    monkeypatch.delenv(ENV_DEFER_HOUSEKEEPING_ON_FAILOVER, raising=False)
    monkeypatch.delenv(ENV_DEFER_HOUSEKEEPING_MAX_SECONDS, raising=False)
    monkeypatch.delenv(ENV_DEFER_HOUSEKEEPING_MAX_AGE_SECONDS, raising=False)
    clear_config_cache()
    yield
    clear_config_cache()


class FakeMember:
    """An LLMProvider member that returns "ok" or raises ``error``."""

    def __init__(self, provider: str, error: BaseException | None = None):
        self.provider = provider
        self.model = f"{provider}-model"
        self.error = error
        self.calls = 0

    async def call(self, **kwargs):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return LLMCallResult(content="ok", usage=TokenUsage())


def _chain(*members):
    return MultiLLMProvider(list(members), LLMStrategyConfig(mode="failover"))


async def _quota_exhausted_chain(retry_in: timedelta):
    """A codex -> claude-code chain whose primary has just answered "quota exhausted"."""
    retry_at = datetime.now(UTC) + retry_in
    codex = FakeMember("openai-codex", ProviderRateLimitResetError(retry_at, "Codex quota exhausted"))
    chain = _chain(codex, FakeMember("claude-code"))
    await chain.call(messages=[])  # served by claude-code; codex is now in backoff
    return chain, retry_at


class _Ctx:
    def __init__(self, value):
        self.value = value

    async def __aenter__(self):
        return self.value

    async def __aexit__(self, *exc):
        return False


class _RecordingConn:
    """Records the status writes the poller makes for the task, and serves the
    operation row the engine reads before running it (status and created_at)."""

    def __init__(self, created_at: datetime):
        self.writes: list[tuple[str, tuple]] = []
        self.created_at = created_at

    async def fetchrow(self, query, *args):
        return {"status": "pending", "created_at": self.created_at}

    def transaction(self):
        return _Ctx(self)

    async def execute(self, query, *args):
        self.writes.append((" ".join(query.split()), args))
        return "UPDATE 1"


class _RecordingBackend:
    _wraps_backend = True  # acquire_with_retry treats it as a DatabaseBackend

    def __init__(self, created_at: datetime):
        self.conn = _RecordingConn(created_at)

    def acquire(self):
        return _Ctx(self.conn)


def _engine(llm):
    """A MemoryEngine with only what execute_task touches; handlers are stubs.

    ``llm`` is the chain consolidation and mental-model refresh (via reflect) run on.
    """
    engine = MemoryEngine.__new__(MemoryEngine)
    engine._audit_logger = None
    engine._consolidation_llm_config = llm
    engine._reflect_llm_config = llm
    engine._reflect_llm_config_at_init = llm
    engine._mental_model_refresh_llm_override = None
    engine._mental_model_refresh_llm_timeout_only = False
    engine._handle_consolidation = AsyncMock(return_value={"memories_processed": 0})
    engine._handle_refresh_mental_model = AsyncMock()
    # The refresh's completion webhook is built from the handler's result; none here.
    engine._mental_model_refreshed_event = MagicMock(return_value=None)
    engine._handle_batch_retain = AsyncMock()
    # The engine's own completion writes (the row read and the poller's writes are faked below).
    engine._mark_operation_completed = AsyncMock()
    engine._mark_operation_completed_and_fire_webhook = AsyncMock()
    return engine


async def _run_in_worker(engine, task_type: str, *, payload: dict | None = None, created_at: datetime | None = None):
    """Run one claimed task through the poller exactly as the worker does.

    ``payload`` is the task's own payload; by default what background housekeeping
    carries (a refresh is flagged automatic, a consolidation is not caller-requested).
    ``created_at`` is the operation row's creation time, now by default.
    """
    backend = _RecordingBackend(created_at or datetime.now(UTC))
    engine._get_backend = AsyncMock(return_value=backend)
    poller = WorkerPoller(backend=backend, worker_id="w-test", executor=engine.execute_task)
    poller._maybe_update_parent_operation = AsyncMock()
    operation_id = str(uuid.uuid4())
    task_dict = {"type": task_type, "operation_type": task_type, "bank_id": BANK, "operation_id": operation_id}
    if task_type == "refresh_mental_model":
        task_dict["mental_model_id"] = "mm-1"
        if payload is None:
            payload = {_REFRESH_AUTOMATIC_KEY: True}
    task_dict.update(payload or {})
    task = ClaimedTask(operation_id=operation_id, task_dict=task_dict, schema=None)
    # The engine binds a bank-scoped task to its bank life through the backend first (#6344);
    # the binding is a no-op here. A held task never reaches it.
    with (
        patch("hindsight_api.worker.poller.get_metrics_collector", return_value=MagicMock()),
        patch("hindsight_api.engine.memory_engine.bind_job_bank", AsyncMock(return_value=nullcontext())),
    ):
        await poller._execute_task_inner(task)
    return backend.conn.writes


def _deferred_until(writes) -> datetime | None:
    """The next_retry_at of a defer write, or None when the task was not deferred."""
    for query, args in writes:
        if "SET status = 'pending', next_retry_at" in query:
            return args[1]
    return None


def _completed(writes) -> bool:
    return any("SET status = 'completed'" in query for query, _ in writes)


@pytest.mark.parametrize(
    ("task_type", "handler"),
    [("consolidation", "_handle_consolidation"), ("refresh_mental_model", "_handle_refresh_mental_model")],
)
async def test_housekeeping_is_deferred_while_the_primary_is_in_quota_backoff(task_type, handler, caplog):
    chain, retry_at = await _quota_exhausted_chain(timedelta(minutes=5))
    engine = _engine(chain)

    with caplog.at_level(logging.INFO, logger="hindsight_api.worker.poller"):
        writes = await _run_in_worker(engine, task_type)

    getattr(engine, handler).assert_not_awaited()
    assert not _completed(writes)
    # Held until the primary's own retry-at (under the 15-minute cap), not failed.
    assert _deferred_until(writes) == retry_at
    assert not any("retry_count" in query or "'failed'" in query for query, _ in writes)
    # One INFO line names the task type, the bank, the member in backoff and the time.
    lines = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO and "deferred until" in r.message]
    assert len(lines) == 1, lines
    assert task_type in lines[0] and BANK in lines[0]
    assert "member 0 (openai-codex/openai-codex-model)" in lines[0]
    assert retry_at.isoformat() in lines[0]


async def test_housekeeping_runs_normally_when_the_primary_is_healthy():
    """A primary that was in backoff and answered again is healthy: nothing is held."""
    codex = FakeMember("openai-codex", ProviderRateLimitResetError(datetime.now(UTC) + timedelta(hours=1), "quota"))
    chain = _chain(codex, FakeMember("claude-code"))
    await chain.call(messages=[])
    assert chain.primary_backoff() is not None
    codex.error = None
    chain._cooldown_until.clear()  # the cooldown ran out; the next call reaches codex
    await chain.call(messages=[])  # codex answers: the backoff is over
    assert chain.primary_backoff() is None

    engine = _engine(chain)
    writes = await _run_in_worker(engine, "consolidation")

    engine._handle_consolidation.assert_awaited_once()
    assert _completed(writes)
    assert _deferred_until(writes) is None


async def test_retain_is_never_deferred():
    chain, _ = await _quota_exhausted_chain(timedelta(hours=2))
    assert chain.primary_backoff() is not None  # the hold would apply to housekeeping
    engine = _engine(chain)
    engine._retain_llm_config = chain

    writes = await _run_in_worker(engine, "batch_retain")

    engine._handle_batch_retain.assert_awaited_once()
    assert _completed(writes)
    assert _deferred_until(writes) is None


async def test_a_single_member_is_never_deferred():
    """No failover member: a call can only go to the primary, so there is nothing to avoid."""
    lone = _chain(FakeMember("openai-codex", ProviderRateLimitResetError(datetime.now(UTC) + timedelta(hours=2))))
    with pytest.raises(ProviderRateLimitResetError):
        await lone.call(messages=[])
    assert lone.primary_backoff() is None

    for llm in (lone, FakeMember("openai-codex")):  # a chain of one, and a bare provider
        engine = _engine(llm)
        writes = await _run_in_worker(engine, "consolidation")
        engine._handle_consolidation.assert_awaited_once()
        assert _completed(writes)
        assert _deferred_until(writes) is None


async def test_the_setting_off_disables_the_hold(monkeypatch):
    monkeypatch.setenv(ENV_DEFER_HOUSEKEEPING_ON_FAILOVER, "false")
    clear_config_cache()
    chain, _ = await _quota_exhausted_chain(timedelta(hours=2))
    assert chain.primary_backoff() is not None
    engine = _engine(chain)

    writes = await _run_in_worker(engine, "consolidation")

    engine._handle_consolidation.assert_awaited_once()
    assert _completed(writes)
    assert _deferred_until(writes) is None


@pytest.mark.parametrize("max_seconds", [None, "600"])
async def test_the_defer_time_is_capped(monkeypatch, max_seconds):
    """A reset hours away is re-checked at the cap (900 s by default), not slept through."""
    if max_seconds is not None:
        monkeypatch.setenv(ENV_DEFER_HOUSEKEEPING_MAX_SECONDS, max_seconds)
        clear_config_cache()
    cap = int(max_seconds or 900)
    chain, retry_at = await _quota_exhausted_chain(timedelta(hours=6))
    engine = _engine(chain)

    before = datetime.now(UTC)
    writes = await _run_in_worker(engine, "consolidation")
    after = datetime.now(UTC)

    until = _deferred_until(writes)
    assert until is not None
    assert before + timedelta(seconds=cap) <= until <= after + timedelta(seconds=cap)
    assert until < retry_at
    engine._handle_consolidation.assert_not_awaited()


async def test_a_rate_limited_primary_is_held_for_its_cooldown_but_a_plain_failure_is_not(monkeypatch):
    """429 without a reset time: held until the primary's cooldown ends. A 5xx is no backoff."""
    clock = [1000.0]
    monkeypatch.setattr("hindsight_api.engine.multi_llm.time.monotonic", lambda: clock[0])

    class RateLimited(Exception):
        status_code = 429

    chain = _chain(FakeMember("openai-codex", RateLimited("slow down")), FakeMember("claude-code"))
    await chain.call(messages=[])
    backoff = chain.primary_backoff()
    assert backoff is not None and backoff.reason == "rate-limit"
    assert timedelta(seconds=55) < backoff.until - datetime.now(UTC) <= timedelta(seconds=60)

    broken = _chain(FakeMember("openai-codex", RuntimeError("502 bad gateway")), FakeMember("claude-code"))
    await broken.call(messages=[])
    assert broken.primary_backoff() is None


async def test_a_held_task_runs_once_the_primarys_retry_at_has_passed(monkeypatch):
    """Held until the primary's retry-at, then released: it runs, and the next call tests member 0.

    The cooldown here is an hour (where repeated quota failures double it to), longer
    than the reset the provider named, so only the provider's retry-at can end the hold.
    """
    retry_at = datetime.now(UTC) + timedelta(minutes=10)
    codex = FakeMember("openai-codex", ProviderRateLimitResetError(retry_at, "Codex quota exhausted"))
    claude = FakeMember("claude-code")
    chain = MultiLLMProvider([codex, claude], LLMStrategyConfig(mode="failover", cooldown_seconds=3600))
    await chain.call(messages=[])  # served by claude-code; codex is in backoff until retry_at
    engine = _engine(chain)

    writes = await _run_in_worker(engine, "consolidation")
    assert _deferred_until(writes) == retry_at
    engine._handle_consolidation.assert_not_awaited()

    class _ElevenMinutesLater(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.now(tz) + timedelta(minutes=11)

    # The chain's wall clock moves past retry_at; its cooldown (monotonic) still has ~49 min.
    monkeypatch.setattr("hindsight_api.engine.multi_llm.datetime", _ElevenMinutesLater)
    codex.error = None  # the quota reopened when the provider said it would
    writes = await _run_in_worker(engine, "consolidation")

    engine._handle_consolidation.assert_awaited_once()
    assert _completed(writes)
    assert _deferred_until(writes) is None
    await chain.call(messages=[])
    assert (codex.calls, claude.calls) == (2, 1)  # member 0 went first again, and answered


@pytest.mark.parametrize(
    ("task_type", "payload", "handler"),
    [
        # POST consolidate (and the re-queued rounds of the run it started)
        ("consolidation", {"caller_requested": True}, "_handle_consolidation"),
        # a manual refresh, or the first build of a new mental model: no automatic flag
        ("refresh_mental_model", {}, "_handle_refresh_mental_model"),
    ],
)
async def test_work_a_caller_asked_for_is_never_held(task_type, payload, handler):
    chain, _ = await _quota_exhausted_chain(timedelta(hours=2))
    assert chain.primary_backoff() is not None  # automatic housekeeping would be held
    engine = _engine(chain)

    writes = await _run_in_worker(engine, task_type, payload=payload)

    getattr(engine, handler).assert_awaited_once()
    assert _completed(writes)
    assert _deferred_until(writes) is None


@pytest.mark.parametrize(("max_age", "age"), [(None, timedelta(hours=25)), ("3600", timedelta(hours=2))])
async def test_an_operation_older_than_the_hold_ceiling_runs_anyway(monkeypatch, caplog, max_age, age):
    """A quota window of days does not hold housekeeping for days: past the ceiling it runs."""
    if max_age is not None:
        monkeypatch.setenv(ENV_DEFER_HOUSEKEEPING_MAX_AGE_SECONDS, max_age)
        clear_config_cache()
    ceiling = timedelta(seconds=int(max_age or 86400))
    chain, _ = await _quota_exhausted_chain(timedelta(days=3))
    engine = _engine(chain)

    # Five minutes short of the ceiling: still held, and no longer than to the ceiling.
    young = datetime.now(UTC) - ceiling + timedelta(minutes=5)
    writes = await _run_in_worker(engine, "consolidation", created_at=young)
    assert _deferred_until(writes) == young + ceiling
    engine._handle_consolidation.assert_not_awaited()

    with caplog.at_level(logging.WARNING, logger="hindsight_api.engine.memory_engine"):
        writes = await _run_in_worker(engine, "consolidation", created_at=datetime.now(UTC) - age)

    engine._handle_consolidation.assert_awaited_once()
    assert _completed(writes)
    assert _deferred_until(writes) is None
    lines = [r.getMessage() for r in caplog.records if "hold ceiling" in r.getMessage()]
    assert len(lines) == 1, lines
    assert BANK in lines[0] and "member 0 (openai-codex/openai-codex-model)" in lines[0]
