"""Amortization experiments for several policies over one DFA bank."""

import hashlib
import json

from typing import Any, Mapping

from recirc.automata import DFA
from recirc.circuit import Circuit
from recirc.common import Word
from recirc.product import ProductAnalysis
from recirc.analysis import quotient_dfa, target_dfa, capped_product
from recirc.synthetic.generators import BenchmarkCase, random_expression
from recirc.measurement import measure
from recirc.online import prepare_monolithic_streaming


def _policy_digest_step(hasher: Any, round_index: int, block: tuple[str, ...]) -> None:
    if round_index:
        hasher.update(b",")
    hasher.update(json.dumps(block, separators=(",", ":")).encode())


def _finish_digest(hasher: Any) -> str:
    hasher.update(b"]")
    return hasher.hexdigest()


def _shared_run(dfas: Mapping[str, DFA], circuits: tuple[Circuit, ...], trace: Word, observed_union_only: bool, backend: str = "reference") -> tuple[str, ...]:
    union = set().union(*(circuit.observed_components for circuit in circuits))
    names = tuple(name for name in dfas if not observed_union_only or name in union)
    machines = tuple(dfas[name] for name in names)
    states = tuple(dfa.initial for dfa in machines)
    vectorized = None
    if backend == "vectorized":
        from recirc.vectorized import VectorizedStates
        vectorized = VectorizedStates(dict(zip(names, machines)))
    pending = [[] for _ in circuits]
    hashers = [hashlib.sha256() for _ in circuits]

    for hasher in hashers:
        hasher.update(b"[")

    for round_index, symbol in enumerate(trace):
        if vectorized is None:
            states = tuple(dfa.step(state, symbol) for dfa, state in zip(machines, states))
            values = {name: state in dfa.accepting for name, dfa, state in zip(names, machines, states)}
        else:
            values = dict(zip(names, vectorized.step(symbol)))
        for index, circuit in enumerate(circuits):
            pending[index].append(symbol)
            block = ()
            if circuit.evaluate(values):
                block = tuple(pending[index])
                pending[index].clear()
            _policy_digest_step(hashers[index], round_index, block)

    return tuple(_finish_digest(hasher) for hasher in hashers)


def _independent_run(dfas: Mapping[str, DFA], circuits: tuple[Circuit, ...], trace: Word, backend: str = "reference") -> tuple[str, ...]:
    if backend == "vectorized":
        return tuple(_shared_run(dfas, (c,), trace, False, backend)[0] for c in circuits)

    names = tuple(dfas)
    machines = tuple(dfas.values())
    digests = []

    for circuit in circuits:
        states = tuple(dfa.initial for dfa in machines)
        pending = []
        hasher = hashlib.sha256()
        hasher.update(b"[")

        for round_index, symbol in enumerate(trace):
            states = tuple(dfa.step(state, symbol) for dfa, state in zip(machines, states))
            values = {name: state in dfa.accepting for name, dfa, state in zip(names, machines, states)}
            pending.append(symbol)
            block = ()
            if circuit.evaluate(values):
                block = tuple(pending)
                pending.clear()
            _policy_digest_step(hasher, round_index, block)

        digests.append(_finish_digest(hasher))

    return tuple(digests)


def _policy_definitions(case: BenchmarkCase, count: int, family: str) -> tuple[str, ...]:
    names = tuple(case.dfas)
    if family == "independent":
        return tuple(random_expression(names, max(1, 2 * len(names)), case.seed + 503 * index) for index in range(1, count + 1))

    base = random_expression(names, max(1, 2 * len(names)), case.seed + 1201)
    definitions = [base]
    for index in range(1, count):
        name = names[index % len(names)]
        if index % 2:
            definitions.append(f"({base} | {name})")
        else:
            definitions.append(f"({base} & ~({name}))")
    return tuple(definitions)


def _monolithic_policies(case: BenchmarkCase, circuits: tuple[Circuit, ...], backend="reference") -> tuple[DFA, ...]:
    return tuple(quotient_dfa(target_dfa(capped_product(case.dfas, circuit, 50000, 30, backend=backend).analysis), backend=backend) for circuit in circuits)


def _monolithic_run(dfas: tuple[DFA, ...], trace: Word) -> tuple[str, ...]:
    return tuple(prepare_monolithic_streaming(dfa).execute(trace, collect_behavior=False).digest for dfa in dfas)


def policy_reuse_experiments(cases: list[BenchmarkCase], policy_counts: tuple[int, ...], repeats: int, minimum_sample_seconds: float, *, backend: str = "reference") -> list[dict[str, object]]:
    bases = [
        case for case in cases
        if case.family == "correlated" and case.seed == 41
        and int(case.parameters["component_count"]) in {4, 8, 16}
    ]
    rows = []

    for case in bases:
        for family in ("small_edit", "independent"):
            for count in policy_counts:
                definitions = _policy_definitions(case, count, family)
                setup = measure(
                    lambda: tuple(Circuit(definition, case.dfas) for definition in definitions),
                    repeats=repeats, minimum_sample_seconds=minimum_sample_seconds,
                )
                circuits = setup.value
                shared_all = measure(
                    lambda: _shared_run(case.dfas, circuits, case.trace, False, backend),
                    repeats=repeats, minimum_sample_seconds=minimum_sample_seconds,
                )
                shared_union = measure(
                    lambda: _shared_run(case.dfas, circuits, case.trace, True, backend),
                    repeats=repeats, minimum_sample_seconds=minimum_sample_seconds,
                )
                independent = measure(
                    lambda: _independent_run(case.dfas, circuits, case.trace, backend),
                    repeats=repeats, minimum_sample_seconds=minimum_sample_seconds,
                )
                if not (shared_all.value == shared_union.value == independent.value):
                    raise AssertionError(f"policy reuse changed releases for {case.case_id}")

                row: dict[str, object] = {
                    "case_id": case.case_id,
                    "backend": backend,
                    "bank_id": case.bank_id or case.case_id,
                    "policy_family": family,
                    "policies": count,
                    "trace_length": len(case.trace),
                    "component_count": len(case.dfas),
                    "component_transition_entries": sum(len(dfa.states) * len(dfa.alphabet) for dfa in case.dfas.values()),
                    "total_policy_gates": sum(circuit.gate_count for circuit in circuits),
                    "union_observations": len(set().union(*(circuit.observed_components for circuit in circuits))),
                    "digests_match_every_round": True,
                }
                row.update(setup.fields("circuit_setup"))
                row.update(shared_all.fields("shared_all_execution"))
                row.update(shared_union.fields("shared_union_execution"))
                row.update(independent.fields("independent_execution"))
                row["shared_all_speedup"] = independent.wall_median / shared_all.wall_median
                row["shared_union_speedup"] = independent.wall_median / shared_union.wall_median

                if len(case.dfas) <= 4 and count <= 8:
                    monolithic = measure(
                        lambda: _monolithic_policies(case, circuits, backend),
                        repeats=repeats, minimum_sample_seconds=minimum_sample_seconds,
                    )
                    row.update(monolithic.fields("monolithic_setup"))
                    row["monolithic_states_total"] = sum(len(dfa.states) for dfa in monolithic.value)
                    row["monolithic_transition_entries_total"] = sum(len(dfa.states) * len(dfa.alphabet) for dfa in monolithic.value)
                    monolithic_execution = measure(
                        lambda: _monolithic_run(monolithic.value, case.trace),
                        repeats=repeats, minimum_sample_seconds=minimum_sample_seconds,
                    )
                    if monolithic_execution.value != independent.value:
                        raise AssertionError(f"monolithic policies changed releases for {case.case_id}")
                    row.update(monolithic_execution.fields("monolithic_execution"))
                rows.append(row)

    return rows
