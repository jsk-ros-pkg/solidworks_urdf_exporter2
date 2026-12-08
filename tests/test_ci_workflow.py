"""Static checks that ci.yml works with a GitHub merge queue.

A merge queue needs the workflow to run on ``merge_group`` events and one
stable check name ("ci-summary") that waits for every other job.
"""

from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

CI_YML = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "ci.yml"
SUMMARY = "ci-summary"


@pytest.fixture(scope="module")
def wf():
    with CI_YML.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def test_runs_on_merge_group(wf):
    # PyYAML (YAML 1.1) loads the bare key ``on`` as the boolean True.
    triggers = set(wf.get("on", wf.get(True)))
    assert {"pull_request", "merge_group", "workflow_dispatch"} <= triggers


def test_ci_summary_needs_every_other_job(wf):
    jobs = wf["jobs"]
    assert SUMMARY in jobs
    job = jobs[SUMMARY]
    assert job.get("name", SUMMARY) == SUMMARY
    assert set(job["needs"]) == set(jobs) - {SUMMARY}


def test_ci_summary_always_runs_and_fails_on_failure_or_cancel(wf):
    job = wf["jobs"][SUMMARY]
    assert str(job["if"]).strip() == "always()"
    run = "\n".join(str(s.get("run", "")) for s in job["steps"])
    assert "failure" in run and "cancelled" in run
    assert "skipped" not in run  # a skipped job must not fail the summary


def test_merge_queue_runs_are_not_cancelled(wf):
    cancel = wf["concurrency"]["cancel-in-progress"]
    assert cancel is not True
    assert "pull_request" in str(cancel)
