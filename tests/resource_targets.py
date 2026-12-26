"""Module-level job functions for the resource-monitor tests (child processes import them)."""

from __future__ import annotations

import time

import numpy as np


def allocate(megabytes: int, hold_seconds: float = 0.6) -> int:
    """Hold ``megabytes`` of touched memory for a moment and return its size in bytes."""
    block = np.ones(megabytes * 1024 * 1024 // 8)
    time.sleep(hold_seconds)
    return int(block.nbytes)


def allocate_gradually(step_megabytes: int, steps: int, pause_seconds: float) -> int:
    """Grow memory step by step, slowly enough for the watcher to see every step."""
    blocks = []
    for _ in range(steps):
        blocks.append(np.ones(step_megabytes * 1024 * 1024 // 8))
        time.sleep(pause_seconds)
    return sum(int(block.nbytes) for block in blocks)


def sleep(seconds: float) -> None:
    time.sleep(seconds)


def fail() -> None:
    raise RuntimeError("deliberate failure")


def double(spec: dict) -> dict:
    """A training-style job: one spec dictionary in, one payload dictionary out."""
    return {"value": spec["x"] * 2}
