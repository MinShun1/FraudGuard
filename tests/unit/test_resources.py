"""Memory budget, monitored child processes, the watchdog and projections."""

from __future__ import annotations

import pytest

from fraudguard.config import Project
from fraudguard.resources import (
    GIB,
    MIB,
    STATUS_ABORTED_MEMORY,
    STATUS_ABORTED_TIME,
    STATUS_FAILED,
    STATUS_OK,
    MemoryPolicy,
    PeakSampler,
    check_can_start,
    fit_line,
    memory_budget,
    own_peak_bytes,
    project_linear,
    run_monitored,
)
from fraudguard.training_config import load_training_config
from tests import resource_targets

POLICY = MemoryPolicy(
    margin_bytes=1 * GIB,
    cap_bytes=8 * GIB,
    min_available_bytes=2 * GIB,
    watchdog_tolerance_bytes=0,
    safety_factor=1.3,
    sample_interval=0.1,
)


def test_policy_comes_from_the_configured_resources(project: Project) -> None:
    policy = MemoryPolicy.from_config(load_training_config(project).resources)
    assert policy.margin_bytes == 1 * GIB
    assert policy.watchdog_tolerance_bytes == GIB // 2
    assert policy.safety_factor == 1.3
    assert policy.sample_interval == 0.5


def test_budget_is_available_minus_margin_capped() -> None:
    assert memory_budget(POLICY, available=4 * GIB) == 3 * GIB
    assert memory_budget(POLICY, available=20 * GIB) == 8 * GIB
    assert memory_budget(POLICY, available=GIB // 2) == 0


def test_no_job_starts_when_too_little_memory_is_free() -> None:
    decision = check_can_start(POLICY, projected_peak_bytes=None, available=GIB)
    assert not decision.ok
    assert "no job starts" in decision.reason


def test_a_job_whose_projection_exceeds_the_budget_does_not_start() -> None:
    decision = check_can_start(POLICY, projected_peak_bytes=4 * GIB, available=4 * GIB)
    assert not decision.ok
    assert "exceeds the memory budget" in decision.reason
    assert decision.budget_bytes == 3 * GIB


def test_a_job_within_budget_starts() -> None:
    decision = check_can_start(POLICY, projected_peak_bytes=2 * GIB, available=4 * GIB)
    assert decision.ok


def test_own_peak_is_reported() -> None:
    peak = own_peak_bytes()
    assert peak is not None and peak > 10 * MIB


def test_peak_sampler_sees_memory_used_inside_the_block() -> None:
    import time

    import numpy as np
    import psutil

    with PeakSampler(interval=0.02) as sampler:
        before = psutil.Process().memory_info().rss
        block = np.ones(150 * MIB // 8)
        time.sleep(0.3)
        del block
    assert sampler.peak_bytes >= before + 120 * MIB


def test_monitored_job_returns_its_result_and_peak() -> None:
    result = run_monitored(
        resource_targets.allocate, args=(200,), budget_bytes=8 * GIB, policy=POLICY
    )
    assert result.status == STATUS_OK
    assert result.payload == 200 * MIB
    assert result.peak_bytes >= 200 * MIB
    assert result.os_peak_bytes is not None and result.os_peak_bytes >= 200 * MIB


def test_watchdog_stops_a_job_above_the_limit() -> None:
    result = run_monitored(
        resource_targets.allocate_gradually,
        args=(50, 12, 0.3),
        budget_bytes=250 * MIB,
        policy=POLICY,
    )
    assert result.status == STATUS_ABORTED_MEMORY
    assert result.payload is None
    assert result.sampled_peak_bytes > 250 * MIB
    assert result.wall_seconds < 30


def test_time_limit_stops_a_job() -> None:
    result = run_monitored(
        resource_targets.sleep,
        args=(60,),
        budget_bytes=8 * GIB,
        policy=POLICY,
        time_limit_seconds=2,
    )
    assert result.status == STATUS_ABORTED_TIME
    assert result.wall_seconds < 30


def test_a_failing_job_reports_its_error() -> None:
    result = run_monitored(resource_targets.fail, budget_bytes=8 * GIB, policy=POLICY)
    assert result.status == STATUS_FAILED
    assert result.error is not None and "deliberate failure" in result.error


def test_fit_line_is_exact_on_a_line() -> None:
    intercept, slope = fit_line([10, 20, 30], [5, 7, 9])
    assert intercept == pytest.approx(3)
    assert slope == pytest.approx(0.2)


def test_projection_is_linear_and_scaled() -> None:
    assert project_linear([100, 200], [300, 500], 400, factor=1.3) == pytest.approx(900 * 1.3)


def test_projection_is_conservative_at_the_edges() -> None:
    # Below the smallest measurement: the value measured there.
    assert project_linear([100, 200], [300, 500], 50) == 300
    # Above the largest: never below the largest measured value, even with a falling line.
    assert project_linear([100, 200], [500, 400], 400) == 500


def test_single_measurement_projects_through_the_base() -> None:
    assert project_linear([100], [300], 300, base=200) == pytest.approx(500)
    with pytest.raises(ValueError, match="base"):
        project_linear([100], [300], 300)
