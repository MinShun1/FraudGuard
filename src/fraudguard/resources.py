"""Memory budget, peak-memory measurement and a watchdog for heavy jobs.

Approved policy (Phase 2 plan, section 7; protocol amendment A1):

- heavy jobs run one at a time, each in its own child process;
- the budget B is the RAM available when a job starts minus a margin, capped at a maximum;
- a job starts only if enough RAM is free at all and its projected peak fits B;
- a watcher samples the child's process tree every 0.5 s; if it exceeds B plus a tolerance,
  the watchdog stops the job and records "aborted: memory";
- nothing is reduced or skipped automatically. Callers stop, report and ask (``stop_and_ask``).
  The only automatic actions allowed are waiting and re-running the identical job.

Peak memory is the larger of the sampled process-tree resident memory and the peak the
operating system reports for the child itself (peak working set on Windows, ``ru_maxrss``
elsewhere), so short spikes between samples are still counted.
"""

from __future__ import annotations

import multiprocessing as mp
import sys
import threading
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import psutil

GIB = 1024**3
MIB = 1024**2

STATUS_OK = "ok"
STATUS_ABORTED_MEMORY = "aborted: memory"
STATUS_ABORTED_TIME = "aborted: time"
STATUS_FAILED = "failed"


@dataclass(frozen=True)
class MemoryPolicy:
    """Memory rules in bytes, built from ``configs/training.yaml`` (``resources``)."""

    margin_bytes: int
    cap_bytes: int
    min_available_bytes: int
    watchdog_tolerance_bytes: int
    safety_factor: float
    sample_interval: float

    @classmethod
    def from_config(cls, resources: Any) -> MemoryPolicy:
        return cls(
            margin_bytes=int(resources.memory_margin_gb * GIB),
            cap_bytes=int(resources.memory_cap_gb * GIB),
            min_available_bytes=int(resources.min_available_gb * GIB),
            watchdog_tolerance_bytes=int(resources.watchdog_tolerance_gb * GIB),
            safety_factor=float(resources.projection_safety_factor),
            sample_interval=float(resources.sample_interval_seconds),
        )


@dataclass(frozen=True)
class StartDecision:
    """Whether a job may start now, and why."""

    ok: bool
    reason: str
    available_bytes: int
    budget_bytes: int
    projected_peak_bytes: int | None


@dataclass(frozen=True)
class JobResult:
    """Outcome of one monitored job."""

    status: str
    wall_seconds: float
    peak_bytes: int
    sampled_peak_bytes: int
    os_peak_bytes: int | None
    budget_bytes: int
    limit_bytes: int
    payload: Any = None
    error: str | None = None


def gib(value: float) -> str:
    """Bytes as a short GiB string, for messages."""
    return f"{value / GIB:.2f} GB"


def available_memory() -> int:
    """RAM the operating system reports as available now, in bytes."""
    return int(psutil.virtual_memory().available)


def memory_budget(policy: MemoryPolicy, available: int | None = None) -> int:
    """Budget B = available RAM minus the margin, capped at the configured maximum."""
    free = available_memory() if available is None else available
    return max(0, min(free - policy.margin_bytes, policy.cap_bytes))


def check_can_start(
    policy: MemoryPolicy, projected_peak_bytes: int | None = None, available: int | None = None
) -> StartDecision:
    """Apply the start rules: enough free RAM at all, and a projected peak within B."""
    free = available_memory() if available is None else available
    budget = memory_budget(policy, free)
    if free < policy.min_available_bytes:
        reason = (
            f"only {gib(free)} available; no job starts below {gib(policy.min_available_bytes)}"
        )
        return StartDecision(False, reason, free, budget, projected_peak_bytes)
    if projected_peak_bytes is not None and projected_peak_bytes > budget:
        reason = (
            f"projected peak {gib(projected_peak_bytes)} exceeds the memory budget "
            f"{gib(budget)} ({gib(free)} available minus {gib(policy.margin_bytes)} margin)"
        )
        return StartDecision(False, reason, free, budget, projected_peak_bytes)
    return StartDecision(True, "within budget", free, budget, projected_peak_bytes)


def own_peak_bytes() -> int | None:
    """Peak resident memory of the current process as reported by the operating system."""
    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", None)  # Windows: peak working set
    if peak is not None:
        return int(peak)
    try:
        import resource  # Unix only
    except ImportError:  # pragma: no cover - platform without either source
        return None
    max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(max_rss) * (1 if sys.platform == "darwin" else 1024)


class PeakSampler:
    """Highest resident memory of this process while a block runs, sampled on a thread.

    Used inside a job to measure one phase (for example fitting) separately from the data
    loading before it, whose larger peak would otherwise hide how the phase grows with size.
    """

    def __init__(self, interval: float = 0.1) -> None:
        self.interval = interval
        self.peak_bytes = 0
        self._process = psutil.Process()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample_once(self) -> None:
        try:
            self.peak_bytes = max(self.peak_bytes, int(self._process.memory_info().rss))
        except psutil.Error:
            return

    def _run(self) -> None:
        while True:
            self._sample_once()
            if self._stop.wait(self.interval):
                return

    def __enter__(self) -> PeakSampler:
        self._sample_once()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self._sample_once()


def _child_main(
    target: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any], conn: Any
) -> None:
    try:
        payload = target(*args, **kwargs)
        conn.send((STATUS_OK, payload, own_peak_bytes(), None))
    except BaseException as exc:  # report every failure to the parent
        error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        conn.send((STATUS_FAILED, None, own_peak_bytes(), error))
    finally:
        conn.close()


def _tree_rss(process: psutil.Process) -> int:
    try:
        members = [process, *process.children(recursive=True)]
    except psutil.Error:
        return 0
    total = 0
    for member in members:
        try:
            total += member.memory_info().rss
        except psutil.Error:
            continue
    return total


def _kill_tree(process: psutil.Process) -> None:
    try:
        children = process.children(recursive=True)
    except psutil.Error:
        children = []
    for member in [*children, process]:
        try:
            member.kill()
        except psutil.Error:
            continue


def run_monitored(
    target: Callable[..., Any],
    *,
    args: Sequence[Any] = (),
    kwargs: Mapping[str, Any] | None = None,
    budget_bytes: int,
    policy: MemoryPolicy,
    time_limit_seconds: float | None = None,
) -> JobResult:
    """Run ``target(*args, **kwargs)`` in a child process under the memory watchdog.

    ``target`` must be importable (a module-level function): the child is started with the
    "spawn" method on every platform. The child's return value comes back as ``payload``.
    """
    context = mp.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    child = context.Process(
        target=_child_main, args=(target, tuple(args), dict(kwargs or {}), sender)
    )
    limit = budget_bytes + policy.watchdog_tolerance_bytes
    started = time.perf_counter()
    child.start()
    sender.close()
    watched = psutil.Process(child.pid)
    sampled_peak = 0
    status: str | None = None
    message: tuple[str, Any, int | None, str | None] | None = None
    while True:
        rss = _tree_rss(watched)
        sampled_peak = max(sampled_peak, rss)
        if rss > limit:
            _kill_tree(watched)
            status = STATUS_ABORTED_MEMORY
            break
        if time_limit_seconds is not None and time.perf_counter() - started > time_limit_seconds:
            _kill_tree(watched)
            status = STATUS_ABORTED_TIME
            break
        if receiver.poll(policy.sample_interval):
            try:
                message = receiver.recv()
            except EOFError:
                message = None
            break
        if not child.is_alive():
            break
    child.join(timeout=60)
    if child.is_alive():  # pragma: no cover - defensive
        _kill_tree(watched)
        child.join(timeout=10)
    wall = time.perf_counter() - started
    receiver.close()

    os_peak: int | None = None
    payload: Any = None
    error: str | None = None
    if status is None:
        if message is None:
            status = STATUS_FAILED
            error = f"child process ended without a result (exit code {child.exitcode})"
        else:
            status, payload, os_peak, error = message
    peak = max(sampled_peak, os_peak or 0)
    return JobResult(
        status=status,
        wall_seconds=wall,
        peak_bytes=peak,
        sampled_peak_bytes=sampled_peak,
        os_peak_bytes=os_peak,
        budget_bytes=budget_bytes,
        limit_bytes=limit,
        payload=payload,
        error=error,
    )


class MemoryBudgetError(RuntimeError):
    """A job did not start, or was stopped, under the memory policy: report and ask."""


class JobFailedError(RuntimeError):
    """A monitored job raised an error or ended without a result."""


def run_job(
    target: Callable[..., Any],
    *,
    label: str,
    policy: MemoryPolicy,
    args: Sequence[Any] = (),
    kwargs: Mapping[str, Any] | None = None,
    projected_peak_bytes: int | None = None,
    time_limit_seconds: float | None = None,
) -> JobResult:
    """Run one heavy job under the approved memory policy and return its result.

    The job starts only if the start rules allow it; it then runs in a monitored child process.
    A refusal or a watchdog stop raises :class:`MemoryBudgetError` (stop and ask): nothing is
    retried with other settings.
    """
    decision = check_can_start(policy, projected_peak_bytes)
    if not decision.ok:
        raise MemoryBudgetError(f"{label} did not start: {decision.reason}")
    result = run_monitored(
        target,
        args=args,
        kwargs=kwargs,
        budget_bytes=decision.budget_bytes,
        policy=policy,
        time_limit_seconds=time_limit_seconds,
    )
    if result.status == STATUS_ABORTED_MEMORY:
        raise MemoryBudgetError(
            f"{label} was stopped by the watchdog at {gib(result.peak_bytes)} (limit "
            f"{gib(result.limit_bytes)}; budget {gib(result.budget_bytes)})"
        )
    if result.status != STATUS_OK:
        raise JobFailedError(f"{label}: {result.status}\n{result.error or ''}".rstrip())
    return result


def fit_line(sizes: Sequence[float], values: Sequence[float]) -> tuple[float, float]:
    """Least-squares straight line ``value = intercept + slope * size``."""
    if len(sizes) != len(values) or len(sizes) < 2:
        raise ValueError("need at least two (size, value) pairs")
    n = len(sizes)
    mean_x = sum(sizes) / n
    mean_y = sum(values) / n
    sxx = sum((x - mean_x) ** 2 for x in sizes)
    if sxx == 0:
        raise ValueError("sizes must not all be equal")
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(sizes, values, strict=True)) / sxx
    return mean_y - slope * mean_x, slope


def project_linear(
    sizes: Sequence[float],
    values: Sequence[float],
    target: float,
    *,
    factor: float = 1.0,
    base: float | None = None,
) -> float:
    """Project a measured quantity to ``target`` rows with a straight line, times ``factor``.

    With two or more measurements the line is a least-squares fit; with one, it runs through
    ``(0, base)`` and that measurement. The projection is conservative: it is never less than
    any value measured at a size up to ``target``, and below the smallest measured size it is
    the value measured there.
    """
    if not sizes or len(sizes) != len(values):
        raise ValueError("need matching, non-empty sizes and values")
    pairs = sorted(zip(sizes, values, strict=True))
    if len(pairs) == 1:
        if base is None:
            raise ValueError("a single measurement needs the size-independent base value")
        (x1, y1) = pairs[0]
        intercept, slope = base, (y1 - base) / x1
    else:
        intercept, slope = fit_line([x for x, _ in pairs], [y for _, y in pairs])
    measured_up_to_target = [y for x, y in pairs if x <= target]
    if not measured_up_to_target:
        value = pairs[0][1]
    else:
        value = max(intercept + slope * target, *measured_up_to_target)
    return max(value, 0.0) * factor
