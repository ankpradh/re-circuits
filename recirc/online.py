"""Matched streaming executors and release-behavior measurements."""

import hashlib
import json
import sys
import time

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Mapping

from recirc.automata import DFA
from recirc.circuit import Circuit
from recirc.common import Word
from recirc.measurement import percentile

if TYPE_CHECKING:
    from recirc.vectorized import VectorizedStates


@dataclass(frozen=True)
class StreamingResult:
    digest: str
    rounds: int
    release_rounds: int
    released_symbols: int
    unreleased_symbols: int
    maximum_release: int
    release_size_median: float
    release_size_p95: float
    maximum_pending: int
    maximum_pending_payload_bytes: int
    maximum_pending_python_bytes: int
    release_delay_median: float
    release_delay_p95: float
    release_delay_maximum: int
    round_latency_median_seconds: float
    round_latency_p95_seconds: float
    component_seconds: float
    circuit_seconds: float
    buffer_seconds: float
    recording_seconds: float
    total_seconds: float


@dataclass(frozen=True)
class CircuitStreamingPlan:
    names: tuple[str, ...]
    machines: tuple[DFA, ...]
    circuit: Circuit
    black_box_components: bool
    backend: str = "reference"
    _vectorized: "VectorizedStates | None" = field(init=False, default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.backend not in ("reference", "vectorized"):
            raise ValueError(f"unknown backend: {self.backend}")
        if self.backend == "vectorized":
            from recirc.vectorized import VectorizedStates
            object.__setattr__(self, "_vectorized", VectorizedStates(dict(zip(self.names, self.machines))))

    def execute(self, trace: Word, *, profile_phases: bool = False, collect_behavior: bool = True) -> StreamingResult:
        return _execute_circuit_plan(self, trace, profile_phases=profile_phases, collect_behavior=collect_behavior)


@dataclass(frozen=True)
class MonolithicStreamingPlan:
    dfa: DFA

    def execute(self, trace: Word, *, profile_phases: bool = False, collect_behavior: bool = True) -> StreamingResult:
        return _execute_monolithic_plan(self, trace, profile_phases=profile_phases, collect_behavior=collect_behavior)


@dataclass(frozen=True)
class ComponentStreamingResult:
    release_rounds: int
    released_symbols: int
    unreleased_symbols: int


@dataclass(frozen=True)
class ComponentStreamingPlan:
    dfa: DFA
    backend: str = "reference"
    _vectorized: "VectorizedStates | None" = field(init=False, default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.backend not in ("reference", "vectorized"):
            raise ValueError(f"unknown backend: {self.backend}")
        if self.backend == "vectorized":
            from recirc.vectorized import VectorizedStates
            object.__setattr__(self, "_vectorized", VectorizedStates({self.dfa.name: self.dfa}))

    def execute(self, trace: Word) -> ComponentStreamingResult:
        """Run one delay enforcer and materialize its release blocks."""
        state = self.dfa.initial
        vectorized = self._vectorized.fresh() if self._vectorized is not None else None
        pending: list[str] = []
        release_rounds = 0
        released_symbols = 0

        for symbol in trace:
            if vectorized is None:
                state = self.dfa.step(state, symbol)
                accepted = state in self.dfa.accepting
            else:
                accepted = vectorized.step(symbol)[0]
            pending.append(symbol)
            if accepted:
                block = tuple(pending)
                release_rounds += 1
                released_symbols += len(block)
                pending.clear()

        return ComponentStreamingResult(release_rounds, released_symbols, len(pending))


@dataclass(frozen=True)
class CombinerStreamingPlan:
    circuit: Circuit
    release_indicators: tuple[dict[str, bool], ...]

    def execute(self, trace: Word) -> StreamingResult:
        """Evaluate release indicators, buffer events, and record output."""
        if len(trace) != len(self.release_indicators):
            raise ValueError("trace and release-indicator sequence have different lengths")

        recorder = _ReleaseRecorder(False)
        total_started = time.perf_counter_ns()
        for round_index, (symbol, values) in enumerate(zip(trace, self.release_indicators)):
            decision = self.circuit.evaluate(values)
            block = recorder.release(round_index, symbol, decision)
            recorder.record(round_index, block)
        total_seconds = (time.perf_counter_ns() - total_started) / 1e9
        return recorder.finish(len(trace), [], 0.0, 0.0, 0.0, 0.0, total_seconds)


class _ReleaseRecorder:
    """Buffer pending events and hash each round's release block."""

    def __init__(self, collect_behavior: bool) -> None:
        self.collect_behavior = collect_behavior
        self.pending: list[str] = []
        self.pending_rounds: list[int] = []
        self.hasher = hashlib.sha256()
        self.hasher.update(b"[")
        self.release_sizes: list[int] = []
        self.release_delays: list[int] = []
        self.maximum_pending = 0
        self.maximum_pending_payload_bytes = 0
        self.maximum_pending_python_bytes = 0
        self.released_symbols = 0
        self.release_rounds = 0

    def release(self, round_index: int, symbol: str, decision: bool) -> tuple[str, ...]:
        self.pending.append(symbol)
        self.pending_rounds.append(round_index)
        if decision:
            block = tuple(self.pending)
            if self.collect_behavior:
                self.release_delays.extend(round_index - origin for origin in self.pending_rounds)
            self.pending.clear()
            self.pending_rounds.clear()
            self.release_rounds += 1
            self.released_symbols += len(block)
        else:
            block = ()
        if self.collect_behavior:
            self.release_sizes.append(len(block))
        self.maximum_pending = max(self.maximum_pending, len(self.pending))
        if self.collect_behavior:
            payload_bytes = sum(len(item.encode("utf-8")) for item in self.pending)
            python_bytes = sys.getsizeof(self.pending) + sum(sys.getsizeof(item) for item in self.pending)
            self.maximum_pending_payload_bytes = max(self.maximum_pending_payload_bytes, payload_bytes)
            self.maximum_pending_python_bytes = max(self.maximum_pending_python_bytes, python_bytes)

        return block

    def record(self, round_index: int, block: tuple[str, ...]) -> None:
        if round_index:
            self.hasher.update(b",")
        self.hasher.update(json.dumps(block, separators=(",", ":")).encode())

    def finish(self, rounds: int, round_latencies: list[float], component_seconds: float, circuit_seconds: float, buffer_seconds: float, recording_seconds: float, total_seconds: float) -> StreamingResult:
        self.hasher.update(b"]")
        nonempty_sizes = [size for size in self.release_sizes if size]

        return StreamingResult(
            digest=self.hasher.hexdigest(),
            rounds=rounds,
            release_rounds=self.release_rounds,
            released_symbols=self.released_symbols,
            unreleased_symbols=len(self.pending),
            maximum_release=max(self.release_sizes, default=0),
            release_size_median=percentile(nonempty_sizes, 0.5),
            release_size_p95=percentile(nonempty_sizes, 0.95),
            maximum_pending=self.maximum_pending,
            maximum_pending_payload_bytes=self.maximum_pending_payload_bytes,
            maximum_pending_python_bytes=self.maximum_pending_python_bytes,
            release_delay_median=percentile(self.release_delays, 0.5),
            release_delay_p95=percentile(self.release_delays, 0.95),
            release_delay_maximum=max(self.release_delays, default=0),
            round_latency_median_seconds=percentile(round_latencies, 0.5),
            round_latency_p95_seconds=percentile(round_latencies, 0.95),
            component_seconds=component_seconds,
            circuit_seconds=circuit_seconds,
            buffer_seconds=buffer_seconds,
            recording_seconds=recording_seconds,
            total_seconds=total_seconds,
        )


def _component_step(names: tuple[str, ...], machines: tuple[DFA, ...], states: tuple[str, ...], pending: list[list[str]], symbol: str, black_box_components: bool) -> tuple[tuple[str, ...], dict[str, bool]]:
    following = tuple(dfa.step(state, symbol) for dfa, state in zip(machines, states))
    values = {}
    for index, (name, dfa, state) in enumerate(zip(names, machines, following)):
        accepted = state in dfa.accepting
        values[name] = accepted
        if black_box_components:
            pending[index].append(symbol)
            if accepted:
                tuple(pending[index])
                pending[index].clear()
    return following, values


def prepare_circuit_streaming(dfas: Mapping[str, DFA], circuit: Circuit, *, observed_only: bool = False, black_box_components: bool = True, backend: str = "reference") -> CircuitStreamingPlan:
    names = tuple(name for name in dfas if not observed_only or name in circuit.observed_components)
    machines = tuple(dfas[name] for name in names)
    return CircuitStreamingPlan(names, machines, circuit, black_box_components, backend)


def prepare_component_streaming(dfa: DFA, *, backend="reference") -> ComponentStreamingPlan:
    return ComponentStreamingPlan(dfa, backend)


def prepare_combiner_streaming(dfas: Mapping[str, DFA], circuit: Circuit, trace: Word, *, backend="reference") -> CombinerStreamingPlan:
    """Precompute component release indicators."""
    names = tuple(name for name in dfas if name in circuit.observed_components)
    states = {name: dfas[name].initial for name in names}
    vectorized = None
    if backend == "vectorized":
        from recirc.vectorized import VectorizedStates
        vectorized = VectorizedStates({n: dfas[n] for n in names})
    indicators = []

    for symbol in trace:
        if vectorized is not None:
            indicators.append(dict(zip(names, vectorized.step(symbol))))
            continue
        values = {}
        for name in names:
            dfa = dfas[name]
            states[name] = dfa.step(states[name], symbol)
            values[name] = states[name] in dfa.accepting
        indicators.append(values)

    return CombinerStreamingPlan(circuit, tuple(indicators))


def _execute_circuit_plan(plan: CircuitStreamingPlan, trace: Word, *, profile_phases: bool, collect_behavior: bool) -> StreamingResult:
    """Execute a circuit plan without retaining cumulative output."""
    names = plan.names
    machines = plan.machines
    circuit = plan.circuit
    states = tuple(dfa.initial for dfa in machines)
    vectorized = plan._vectorized.fresh() if plan._vectorized is not None else None
    component_pending = [[] for _ in machines]
    recorder = _ReleaseRecorder(collect_behavior)
    component_ns = circuit_ns = buffer_ns = recording_ns = 0
    round_latencies: list[float] = []
    total_started = time.perf_counter_ns()

    for round_index, symbol in enumerate(trace):
        round_started = time.perf_counter_ns() if profile_phases else 0
        if vectorized is None:
            states, values = _component_step(names, machines, states, component_pending, symbol, plan.black_box_components)
        else:
            values = dict(zip(names, vectorized.step(symbol)))
            if plan.black_box_components:
                for pending, accepted in zip(component_pending, values.values()):
                    pending.append(symbol)
                    if accepted:
                        tuple(pending)
                        pending.clear()
        after_components = time.perf_counter_ns() if profile_phases else 0
        decision = circuit.evaluate(values)
        after_circuit = time.perf_counter_ns() if profile_phases else 0

        block = recorder.release(round_index, symbol, decision)
        after_buffer = time.perf_counter_ns() if profile_phases else 0
        recorder.record(round_index, block)
        after_recording = time.perf_counter_ns() if profile_phases else 0
        if profile_phases:
            component_ns += after_components - round_started
            circuit_ns += after_circuit - after_components
            buffer_ns += after_buffer - after_circuit
            recording_ns += after_recording - after_buffer
            round_latencies.append((after_recording - round_started) / 1e9)

    total_seconds = (time.perf_counter_ns() - total_started) / 1e9

    return recorder.finish(len(trace), round_latencies, component_ns / 1e9, circuit_ns / 1e9, buffer_ns / 1e9, recording_ns / 1e9, total_seconds)


def run_circuit_streaming(dfas: Mapping[str, DFA], circuit: Circuit, trace: Word, *, observed_only: bool = False, black_box_components: bool = True, profile_phases: bool = False, collect_behavior: bool = True, backend: str = "reference") -> StreamingResult:
    """Run a circuit with component release blocks or DFA acceptance states."""
    plan = prepare_circuit_streaming(dfas, circuit, observed_only=observed_only, black_box_components=black_box_components, backend=backend)
    return plan.execute(trace, profile_phases=profile_phases, collect_behavior=collect_behavior)


def _execute_monolithic_plan(plan: MonolithicStreamingPlan, trace: Word, *, profile_phases: bool, collect_behavior: bool) -> StreamingResult:
    state = plan.dfa.initial
    recorder = _ReleaseRecorder(collect_behavior)
    transition_ns = decision_ns = buffer_ns = recording_ns = 0
    round_latencies: list[float] = []
    total_started = time.perf_counter_ns()

    for round_index, symbol in enumerate(trace):
        round_started = time.perf_counter_ns() if profile_phases else 0
        state = plan.dfa.step(state, symbol)
        after_transition = time.perf_counter_ns() if profile_phases else 0
        decision = state in plan.dfa.accepting
        after_decision = time.perf_counter_ns() if profile_phases else 0

        block = recorder.release(round_index, symbol, decision)
        after_buffer = time.perf_counter_ns() if profile_phases else 0
        recorder.record(round_index, block)
        after_recording = time.perf_counter_ns() if profile_phases else 0
        if profile_phases:
            transition_ns += after_transition - round_started
            decision_ns += after_decision - after_transition
            buffer_ns += after_buffer - after_decision
            recording_ns += after_recording - after_buffer
            round_latencies.append((after_recording - round_started) / 1e9)

    total_seconds = (time.perf_counter_ns() - total_started) / 1e9

    return recorder.finish(len(trace), round_latencies, transition_ns / 1e9, decision_ns / 1e9, buffer_ns / 1e9, recording_ns / 1e9, total_seconds)


def prepare_monolithic_streaming(dfa: DFA) -> MonolithicStreamingPlan:
    return MonolithicStreamingPlan(dfa)


def run_monolithic_streaming(dfa: DFA, trace: Word, *, profile_phases: bool = False, collect_behavior: bool = True) -> StreamingResult:
    """Run a monolithic DFA with the same output recording as the circuit."""
    return prepare_monolithic_streaming(dfa).execute(trace, profile_phases=profile_phases, collect_behavior=collect_behavior)


def run_streaming(dfas: Mapping[str, DFA], circuit: Circuit, trace: Word, observed_only: bool = False) -> StreamingResult:
    """Run a black-box circuit with phase timings."""
    return run_circuit_streaming(dfas, circuit, trace, observed_only=observed_only, black_box_components=True, profile_phases=True)
