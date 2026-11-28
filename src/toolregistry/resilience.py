"""Retry with exponential backoff + full jitter, and a per-tool circuit breaker."""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TypeVar

from toolregistry.errors import CircuitOpenError, ToolError

T = TypeVar("T")


@dataclass
class RetryPolicy:
    max_attempts: int = 4
    base_s: float = 0.05
    cap_s: float = 1.0
    seed: int | None = None
    sleep: Callable[[float], None] = time.sleep
    _rng: random.Random = field(init=False)

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    def delay(self, attempt: int) -> float:
        return self._rng.uniform(0, min(self.cap_s, self.base_s * 2**attempt))

    def run(self, fn: Callable[[], T]) -> tuple[T, int]:
        for attempt in range(self.max_attempts):
            try:
                return fn(), attempt + 1
            except ToolError as exc:
                if not exc.retryable or attempt == self.max_attempts - 1:
                    raise
                self.sleep(self.delay(attempt))
        raise AssertionError("unreachable")


@dataclass
class CircuitBreaker:
    """Opens after ``threshold`` consecutive failures; half-opens after ``cooldown`` calls."""

    threshold: int = 5
    cooldown: int = 20
    failures: int = 0
    open_for: int = 0
    trips: int = 0

    def guard(self) -> None:
        if self.open_for > 0:
            self.open_for -= 1
            raise CircuitOpenError("circuit open: tool is failing, try later or use a fallback")

    def success(self) -> None:
        self.failures = 0

    def failure(self) -> None:
        self.failures += 1
        if self.failures >= self.threshold:
            self.open_for, self.failures = self.cooldown, 0
            self.trips += 1
