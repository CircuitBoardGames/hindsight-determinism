"""Every job of upstream's scheduled perf-test workflow runs only in the upstream repository (fork).

The jobs need upstream's secrets (Vertex AI, Gemini, the dashboard token). On this fork they failed
for an hour a day until each was guarded on `github.repository`. A port merges upstream's file, and a
job upstream added since arrives unguarded: v1.3.2 brought `system-evals` in that way
(hindsight-determinism#56). The fork's own CI reads .forgejo/workflows only, so nothing there notices.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "perf-test.yml"
GUARD = "    if: github.repository == 'vectorize-io/hindsight'"


def unguarded_jobs(workflow: str) -> list[str]:
    """Names of the jobs whose own `if:` does not start with the upstream-repository guard."""
    jobs = workflow.split("\njobs:\n", 1)[1]
    blocks = re.split(r"^  ([A-Za-z0-9_-]+):\n", jobs, flags=re.M)[1:]
    return [name for name, body in zip(blocks[::2], blocks[1::2]) if not re.search(f"^{re.escape(GUARD)}", body, re.M)]


def test_every_perf_test_job_is_guarded_to_the_upstream_repository():
    if not WORKFLOW.exists():
        pytest.skip("not a repository checkout: no .github/workflows")
    workflow = WORKFLOW.read_text()
    # In scope: the split found the jobs this file is known to have, not an empty list.
    assert {"perf-test", "amb", "obs", "system-evals"} <= set(re.findall(r"^  ([A-Za-z0-9_-]+):\n", workflow, re.M))
    assert unguarded_jobs(workflow) == []
