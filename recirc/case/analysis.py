"""Offline analyses, workload replay, and timing for case studies."""

import statistics
import time

from typing import Mapping

from recirc.automata import DFA
from recirc.circuit import Circuit
from recirc.common import Word
from recirc.enforcement import CircuitEnforcer
from recirc.memory import MemoryAnalysis
from recirc.product import ProductAnalysis
from recirc.analysis import ordinary_support
from recirc.case.dsl import CaseStudy, Policy
from recirc.measurement import measure, percentile
from recirc.online import prepare_circuit_streaming, prepare_monolithic_streaming


def _single(dfa: DFA) -> ProductAnalysis:
    return ProductAnalysis.build({"M": dfa}, Circuit("M", ("M",)))


def memory_profile(dfa: DFA) -> dict[str, object]:
    """Pending-length bound and pending-information regime of one DFA."""
    memory = MemoryAnalysis(_single(dfa))
    regime, degree = memory.memory_growth()
    rejecting = memory.rejecting_graph()
    live = memory.rejecting_graph(live_only=True)
    
    return {
        "buffer_bound": memory.buffer_bound(),
        "live_bound": _live_bound(memory, live),
        "regime": regime,
        "degree": degree,
        "rejecting_states": len(rejecting),
        "live_rejecting_states": len(live),
    }


def _live_bound(memory: MemoryAnalysis, live: dict) -> int | None:
    """Longest pending suffix that can still be released, or None if unbounded."""
    order = memory._topological_order(live)
    
    if len(order) != len(live):
        return None

    nonempty = {target for row in memory.product.transitions.values() for target in row.values()}
    longest = {state: 1 if state in nonempty else 0 for state in live}
    
    for state in order:
        if longest[state]:
            for target in live[state]:
                longest[target] = max(longest[target], longest[state] + 1)
    
    return max(longest.values(), default=0)


def residual_bits(dfa: "engine.Monolith", max_h: int, budget: int = 400_000) -> list[int]:
    """Least state bits b(h) for h = 0..max_h, stopping at an enumeration budget.

    This follows recirc.analysis.residual_counts on an integer-state DFA but
    stops once the frontier of live pending words exceeds the budget, so
    linear-regime policies over large alphabets report a prefix of the curve.
    """
    import numpy as np

    table, accept = dfa.array, dfa.accept
    n, sigma = table.shape
    _, classes = np.unique(accept, return_inverse=True)
    classes = classes.reshape(-1).astype(np.int64)
    count = int(classes.max()) + 1

    while True:
        sig = np.concatenate([classes[:, None], classes[table]], axis=1)
        _, refined = np.unique(sig, axis=0, return_inverse=True)
        refined = refined.reshape(-1)
        if refined.max() + 1 == count:
            break
        classes, count = refined, int(refined.max()) + 1

    _, plus = np.unique(classes[table], axis=0, return_inverse=True)
    plus = plus.reshape(-1)
    live = dfa.live
    rows = table.tolist()
    starts = {dfa.initial} | set(np.flatnonzero(accept).tolist())
    current = {((), q) for q in starts}
    seen: set[object] = set()
    bits = []

    for h in range(max_h + 1):
        for word, state in current:
            seen.add((word, int(plus[state])) if live[state] else "dead")
        total = len(seen)
        bits.append(0 if total <= 1 else (total - 1).bit_length())
        if h == max_h:
            break

        following = set()
        for word, state in current:
            if not live[state]:
                continue
            for a in range(sigma):
                target = rows[state][a]
                if not accept[target]:
                    following.add((word + (a,), target))
                    if len(following) > budget:
                        return bits
        if len(following) > budget:
            break
        current = following

    return bits


def _observed(bank: Mapping[str, DFA], policy: Policy) -> tuple[dict[str, DFA], Circuit]:
    names = tuple(Circuit(policy.expression, bank).observed_components)
    ordered = tuple(name for name in bank if name in names)
    sub = {name: bank[name] for name in ordered}
    return sub, Circuit(policy.expression, ordered)


def analyze_policy(study: CaseStudy, policy: Policy, *, state_limit: int, time_limit: float, residual_h: int, support_seconds: float = 60.0, reach_limit: int = 0, backend: str = "reference") -> dict[str, object]:
    """Monolithic-side analyses of one policy, from the reachable product."""
    sub, circuit = _observed(study.bank, policy)
    record: dict[str, object] = {
        "study": study.key,
        "backend": backend,
        "policy": policy.name,
        "expression": policy.expression,
        "observed": list(sub),
        "components": len(sub),
        "component_states": sum(len(d.states) for d in sub.values()),
        "component_max_states": max(len(d.states) for d in sub.values()),
        "component_transitions": sum(len(d.states) * len(d.alphabet) for d in sub.values()),
        "sigma": len(study.sigma),
        "gates": circuit.gate_count,
        "depth": circuit.depth,
        "cartesian_states": _prod(len(d.states) for d in sub.values()),
    }

    if backend == "reference":
        from recirc.case.reference import analyze
        return analyze(record, sub, circuit, state_limit, time_limit, residual_h,
                       support_seconds, reach_limit)

    if backend != "vectorized":
        raise ValueError(f"unknown backend: {backend}")

    from recirc import vectorized as engine

    bank = engine.Bank.compile(sub)
    try:
        product = engine.explore(bank, state_limit, time_limit)
    except engine.Limit as exc:
        record["status"] = f"limit:{exc.reason}"
        record["product_states"] = exc.states
        record["product_exact"] = False
        record["product_seconds"] = exc.seconds
        if reach_limit:
            if engine._radix([len(t) for t in bank.tables]) is None:
                record["reach_status"] = "unsupported:exact-key-overflow"
                return record

            reach = engine.explore_reach(bank, reach_limit, time_limit)
            record["reach_states"] = reach.states
            record["reach_complete"] = reach.complete
            record["reach_seconds"] = reach.seconds
            if reach.complete:
                record["product_states"] = reach.states
                record["product_exact"] = True
                _support(record, circuit, tuple(sub), reach.vectors, support_seconds)
        return record

    record["product_seconds"] = product.seconds
    record["product_states"] = len(product.digits)
    record["product_exact"] = True
    _support(record, circuit, tuple(sub), engine.reachable_vectors(product), support_seconds)
    accept = engine.circuit_labels(product, circuit)
    started = time.perf_counter()

    try:
        classes, count = engine.minimize(product.succ, accept, time_limit)
    except engine.Limit as exc:
        record["status"] = "limit:minimize"
        record["minimize_seconds"] = exc.seconds
        return record

    record["minimize_seconds"] = time.perf_counter() - started
    record["minimal_states"] = count
    record["monolithic_transitions"] = count * len(study.sigma)
    record["status"] = "complete"

    table, final, initial = engine.minimal_table(product, accept, classes, count)
    started = time.perf_counter()
    record.update({f"target_{k}": v for k, v in engine.pending_memory(table, final).items()})
    record["memory_seconds"] = time.perf_counter() - started
    monolith = engine.Monolith(table, final, initial, study.sigma)
    record["target_bits"] = residual_bits(monolith, residual_h) if count <= 50_000 else None
    record["_quotient"] = monolith

    return record


def _support(record, circuit: Circuit, names: tuple[str, ...], vectors, support_seconds: float) -> None:
    import numpy as np

    from recirc import vectorized as engine

    labels = np.array([
        circuit.evaluate({n: bool((int(v) >> i) & 1) for i, n in enumerate(names)})
        for v in vectors
    ])
    record["reachable_vectors"] = len(vectors)
    record["cube_vectors"] = 2 ** len(names)
    record["accepting_vectors"] = int(labels.sum())
    boolean = ordinary_support(circuit) if len(names) <= 16 else names
    candidates = [names.index(b) for b in boolean]
    support, exact = engine.minimum_support(vectors, labels, candidates, support_seconds)
    record["boolean_support"] = list(boolean)
    record["minimum_support"] = [names[i] for i in support]
    record["minimum_support_exact"] = exact
    record["dropped"] = [b for b in boolean if names.index(b) not in support]


def _prod(values) -> int:
    result = 1
    for value in values:
        result *= value
    return result


def replay(study: CaseStudy, policy: Policy, quotient: "engine.Monolith | None", traces: list[tuple[str, Word]], *, backend: str = "reference") -> dict[str, object]:
    """Replay labelled workloads through the black-box circuit enforcer."""
    sub, circuit = _observed(study.bank, policy)
    delays: list[int] = []
    events = released = held_live = held_dead = held = 0
    blocked = waiting = 0
    max_pending = 0
    mismatches = 0
    admitted: dict[str, list[int]] = {}

    for kind, trace in traces:
        enforcer = CircuitEnforcer.from_dfas(sub, circuit, backend=backend)
        state = quotient.initial if quotient is not None else None
        arrivals: list[int] = []

        for index, symbol in enumerate(trace):
            step = enforcer.step(symbol)
            if quotient is not None:
                state = quotient.step(state, symbol)
                mismatches += (state in quotient.accepting) != step.circuit_value
            arrivals.append(index)
            if step.circuit_value:
                delays.extend(index - arrival for arrival in arrivals)
                released += len(arrivals)
                arrivals.clear()
            max_pending = max(max_pending, len(arrivals))

        events += len(trace)
        counts = admitted.setdefault(kind, [0, 0])
        counts[0] += 1
        counts[1] += not arrivals
        if arrivals:
            held += len(arrivals)
            if quotient is None:
                continue
            if quotient.live[state]:
                held_live += len(arrivals)
                waiting += 1
            else:
                held_dead += len(arrivals)
                blocked += 1

    return {
        "traces": len(traces),
        "events": events,
        "released_fraction": released / events if events else 0.0,
        "complete_fraction": sum(c[1] for c in admitted.values()) / len(traces),
        "held": held,
        "held_live": held_live,
        "held_dead": held_dead,
        "traces_blocked": blocked,
        "traces_waiting": waiting,
        "delay_mean": statistics.fmean(delays) if delays else 0.0,
        "delay_p95": percentile(delays, 0.95),
        "delay_max": max(delays, default=0),
        "delayed_fraction": sum(d > 0 for d in delays) / len(delays) if delays else 0.0,
        "max_pending": max_pending,
        "mismatches": mismatches if quotient is not None else None,
        "admitted": {k: v[1] / v[0] for k, v in sorted(admitted.items())},
    }


def timing_sessions(workload, event_limit):
    """Keep session boundaries while restricting the total number of events."""
    sessions = []
    remaining = event_limit

    for _, trace in workload:
        part = trace[:remaining]
        if part:
            sessions.append(part)
            remaining -= len(part)
        if remaining <= 0:
            break

    if not sessions:
        raise ValueError("timing requires at least one event")

    return tuple(sessions)


def execute_sessions(plan, sessions):
    """Return one digest per complete session, each from a fresh execution."""
    return tuple(plan.execute(trace, collect_behavior=False).digest for trace in sessions)


def timing(study: CaseStudy, policy: Policy, quotient, sessions: tuple[Word, ...], *, backend: str = "reference") -> dict[str, object]:
    """Matched timings with fresh enforcer state for each independent session."""
    sub, circuit = _observed(study.bank, policy)
    circuit_plan = prepare_circuit_streaming(sub, circuit, observed_only=True, black_box_components=True, backend=backend)
    circuit_run = measure(lambda: execute_sessions(circuit_plan, sessions), repeats=5, minimum_sample_seconds=0.05)
    n = sum(map(len, sessions))
    record = {
        "timing_events": n,
        "timing_sessions": len(sessions),
        "timing_protocol": "independent-sessions-v1",
        "circuit_us_per_event": 1e6 * circuit_run.wall_median / n,
        "monolithic_us_per_event": None,
        **circuit_run.fields("circuit_timing"),
    }

    if quotient is not None:
        monolithic_plan = prepare_monolithic_streaming(quotient)
        monolithic_run = measure(lambda: execute_sessions(monolithic_plan, sessions), repeats=5, minimum_sample_seconds=0.05)

        if circuit_run.value != monolithic_run.value:
            raise AssertionError(f"{study.key}:{policy.name} release digests differ")
        record["monolithic_us_per_event"] = 1e6 * monolithic_run.wall_median / n
        record.update(monolithic_run.fields("monolithic_timing"))

    return record
