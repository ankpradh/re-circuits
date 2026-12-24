"""Repeatable wall-time, CPU-time, and Python-allocation measurements."""

import statistics
import time
import tracemalloc

from dataclasses import dataclass
from typing import Callable, Generic, TypeVar


T = TypeVar("T")


def percentile(values: list[float] | tuple[float, ...], fraction: float) -> float:
    """Linearly interpolated percentile, or zero for an empty sample."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return float(ordered[lower] * (1.0 - weight) + ordered[upper] * weight)


@dataclass(frozen=True)
class Measurement(Generic[T]):
    value: T
    wall_samples: tuple[float, ...]
    cpu_samples: tuple[float, ...]
    batch_size: int
    peak_python_bytes: int

    @property
    def wall_median(self) -> float:
        return statistics.median(self.wall_samples)

    @property
    def wall_iqr(self) -> float:
        return percentile(self.wall_samples, 0.75) - percentile(self.wall_samples, 0.25)

    @property
    def cpu_median(self) -> float:
        return statistics.median(self.cpu_samples)

    def fields(self, prefix: str) -> dict[str, object]:
        return {
            f"{prefix}_seconds_median": self.wall_median,
            f"{prefix}_seconds_iqr": self.wall_iqr,
            f"{prefix}_seconds_samples": list(self.wall_samples),
            f"{prefix}_cpu_seconds_median": self.cpu_median,
            f"{prefix}_cpu_seconds_samples": list(self.cpu_samples),
            f"{prefix}_batch_size": self.batch_size,
            f"{prefix}_peak_python_bytes": self.peak_python_bytes,
        }


def measure(function: Callable[[], T], *, repeats: int, minimum_sample_seconds: float, warmups: int = 1, maximum_batch_size: int = 4096, maximum_repeats: int = 15) -> Measurement[T]:
    """Measure per-call time in calibrated batches and allocations separately."""
    if repeats < 1:
        raise ValueError("measurement repeats must be positive")

    if minimum_sample_seconds <= 0:
        raise ValueError("minimum sample duration must be positive")

    for _ in range(max(0, warmups)):
        function()

    batch_size = 1
    while True:
        started = time.perf_counter()
        for _ in range(batch_size):
            function()
        elapsed = time.perf_counter() - started
        if elapsed >= minimum_sample_seconds or batch_size >= maximum_batch_size:
            break
        batch_size = min(maximum_batch_size, batch_size * 2)

    wall_samples = []
    cpu_samples = []
    value = None

    def collect_sample() -> None:
        nonlocal value
        wall_started = time.perf_counter()
        cpu_started = time.process_time()
        for _ in range(batch_size):
            value = function()
        cpu_elapsed = time.process_time() - cpu_started
        wall_elapsed = time.perf_counter() - wall_started
        wall_samples.append(wall_elapsed / batch_size)
        cpu_samples.append(cpu_elapsed / batch_size)

    for _ in range(repeats):
        collect_sample()

    while (
        len(wall_samples) < max(repeats, maximum_repeats)
        and statistics.median(wall_samples) > 0
        and (percentile(wall_samples, 0.75) - percentile(wall_samples, 0.25)) / statistics.median(wall_samples) > 0.1
    ):
        collect_sample()

    tracemalloc.start()
    try:
        function()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    return Measurement(value, tuple(wall_samples), tuple(cpu_samples), batch_size, peak)
