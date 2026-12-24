"""Seeded component DFA, circuit, and trace generators."""

import hashlib
import json
import math
import random

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import yaml

from recirc.automata import DFA
from recirc.circuit import Circuit
from recirc.common import Word
from recirc.product import ProductAnalysis


BENCHMARK_SCHEMA_VERSION = 2
GENERATOR_VERSION = "2.0"


@dataclass(frozen=True)
class BenchmarkCase:
    case_id: str
    family: str
    tier: str
    seed: int
    dfas: Mapping[str, DFA]
    circuit_expression: str
    trace: Word
    parameters: Mapping[str, object]
    bank_id: str | None = None
    circuit_kind: str = "generated"
    trace_kind: str = "random"

    @property
    def circuit(self) -> Circuit:
        return Circuit(self.circuit_expression, self.dfas)


def alphabet(size: int) -> tuple[str, ...]:
    if size < 1 or size > 16:
        raise ValueError("alphabet size must lie between 1 and 16")
    return tuple(f"e{i:x}" for i in range(size))


def _accepting(states: tuple[str, ...], density: float, rng: random.Random) -> frozenset[str]:
    count = min(len(states), max(1, round(density * len(states))))
    return frozenset(rng.sample(states, count))


def random_dfa(name: str, sigma: tuple[str, ...], state_count: int, accepting_density: float, seed: int, accessible: bool = True) -> DFA:
    if state_count < 1:
        raise ValueError("state count must be positive")

    rng = random.Random(seed)
    states = tuple(f"{name.lower()}_{i}" for i in range(state_count))
    transitions: dict[str, dict[str, str]] = {}

    for i, state in enumerate(states):
        row = {symbol: rng.choice(states) for symbol in sigma}
        if accessible and i + 1 < state_count:
            row[sigma[0]] = states[i + 1]
        transitions[state] = row

    return DFA(name, sigma, states, states[0], _accepting(states, accepting_density, rng), transitions)


def random_bank(component_count: int, state_count: int, alphabet_size: int, accepting_density: float, seed: int, accessible: bool = True) -> dict[str, DFA]:
    sigma = alphabet(alphabet_size)
    return {
        f"A{i}": random_dfa(f"A{i}", sigma, state_count, accepting_density, seed * 1009 + i * 9173, accessible)
        for i in range(component_count)
    }


def random_bank_sizes(state_counts: tuple[int, ...], alphabet_size: int, accepting_density: float, seed: int, accessible: bool = True) -> dict[str, DFA]:
    sigma = alphabet(alphabet_size)
    return {
        f"A{i}": random_dfa(f"A{i}", sigma, state_count, accepting_density, seed * 1009 + i * 9173, accessible)
        for i, state_count in enumerate(state_counts)
    }


def correlated_bank(component_count: int, state_count: int, alphabet_size: int, seed: int) -> dict[str, DFA]:
    """Construct components with known relations on one transition graph."""
    sigma = alphabet(alphabet_size)
    rng = random.Random(seed)
    states = tuple(f"q{i}" for i in range(state_count))
    transitions: dict[str, dict[str, str]] = {}

    for i, state in enumerate(states):
        row = {symbol: rng.choice(states) for symbol in sigma}
        if i + 1 < state_count:
            row[sigma[0]] = states[i + 1]
        transitions[state] = row

    base = _accepting(states, 0.4, rng)
    complement = frozenset(states) - base
    additional = tuple(state for state in states if state not in base)
    if additional:
        superset = base | frozenset(rng.sample(additional, min(len(additional), max(1, state_count // 3))))
    else:
        superset = base
    accepting_sets = (base, base, complement, superset)
    bank = {}

    for i in range(component_count):
        if i < len(accepting_sets):
            accepting = accepting_sets[i]
        else:
            accepting = _accepting(states, 0.5, rng)
        name = f"A{i}"
        bank[name] = DFA(name, sigma, states, states[0], accepting, transitions)

    return bank


def balanced_expression(names: tuple[str, ...], op: str) -> str:
    if not names:
        return "False"
    current = list(names)
    while len(current) > 1:
        following = []
        for i in range(0, len(current), 2):
            if i + 1 == len(current):
                following.append(current[i])
            else:
                following.append(f"({current[i]} {op} {current[i + 1]})")
        current = following
    return current[0]


def deep_expression(names: tuple[str, ...], op: str) -> str:
    if not names:
        return "False"
    expression = names[0]
    for name in names[1:]:
        expression = f"({expression} {op} {name})"
    return expression


def shared_expression(names: tuple[str, ...]) -> str:
    if len(names) < 4:
        return balanced_expression(names, "|")
    left = f"({names[0]} & {names[1]})"
    right = f"({names[2]} | {names[3]})"
    return f"(({left} | {right}) & ({left} | ~({right})))"


def random_expression(names: tuple[str, ...], requested_gates: int, seed: int) -> str:
    """Generate a seeded expression with shared subexpressions."""
    rng = random.Random(seed)
    pool = list(names)
    if not pool:
        return "False"

    expression = rng.choice(pool)

    for gate in range(max(0, requested_gates)):
        if gate % 5 == 4:
            expression = f"~({expression})"
        else:
            other = rng.choice(pool + [expression])
            op = "&" if rng.random() < 0.5 else "|"
            expression = f"({expression} {op} {other})"
        if gate % 3 == 2:
            pool.append(expression)

    return expression


def correlated_expression(component_count: int) -> str:
    if component_count < 4:
        return balanced_expression(tuple(f"A{i}" for i in range(component_count)), "|")
    redundant = "((A0 & A1) | (A0 & A2) | (A0 & A3))"
    if component_count == 4:
        return redundant
    tail = balanced_expression(tuple(f"A{i}" for i in range(4, component_count)), "|")
    return f"({redundant} | ({tail} & A0))"


def random_trace(sigma: tuple[str, ...], length: int, seed: int) -> Word:
    rng = random.Random(seed)
    return tuple(rng.choice(sigma) for _ in range(length))


def product_density_bank(component_count: int, state_count: int, independent_groups: int) -> dict[str, DFA]:
    """Construct a bank with exactly q^groups reachable product tuples."""
    if not 1 <= independent_groups <= component_count:
        raise ValueError("independent group count must lie between 1 and n")

    sigma = tuple(f"inc{group}" for group in range(independent_groups))
    bank = {}

    for index in range(component_count):
        name = f"A{index}"
        states = tuple(f"{name.lower()}_{value}" for value in range(state_count))
        group = index % independent_groups
        transitions = {
            state: {
                symbol: states[(value + 1) % state_count] if symbol == f"inc{group}" else state
                for symbol in sigma
            }
            for value, state in enumerate(states)
        }
        bank[name] = DFA(name, sigma, states, states[0], frozenset({states[-1]}), transitions)

    return bank


def _relation_holds(left: DFA, right: DFA, relation: str) -> bool:
    queue = [(left.initial, right.initial)]
    seen = set(queue)

    while queue:
        left_state, right_state = queue.pop()
        left_accepts = left_state in left.accepting
        right_accepts = right_state in right.accepting
        if relation == "equal" and left_accepts != right_accepts:
            return False
        if relation == "complement" and left_accepts == right_accepts:
            return False
        if relation == "subset" and left_accepts and not right_accepts:
            return False
        for symbol in left.alphabet:
            successor = (left.step(left_state, symbol), right.step(right_state, symbol))
            if successor not in seen:
                seen.add(successor)
                queue.append(successor)

    return True


def validate_case(case: BenchmarkCase) -> dict[str, object]:
    """Check structural and generator invariants."""
    if not case.dfas:
        raise AssertionError(f"empty DFA bank in {case.case_id}")

    sigma = next(iter(case.dfas.values())).alphabet
    if any(dfa.alphabet != sigma for dfa in case.dfas.values()):
        raise AssertionError(f"nonidentical alphabets in {case.case_id}")

    if any(symbol not in sigma for symbol in case.trace):
        raise AssertionError(f"trace outside alphabet in {case.case_id}")

    circuit = case.circuit
    if circuit.variables != set(case.dfas):
        raise AssertionError(f"circuit inputs differ from bank in {case.case_id}")

    reachable_counts = {}

    for name, dfa in case.dfas.items():
        reachable = {dfa.initial}
        frontier = {dfa.initial}
        while frontier:
            following = {dfa.step(state, symbol) for state in frontier for symbol in sigma} - reachable
            reachable |= following
            frontier = following
        reachable_counts[name] = len(reachable)
        if case.parameters.get("accessible") is True and len(reachable) != len(dfa.states):
            raise AssertionError(f"inaccessible state in accessible case {case.case_id}")

    relations = {}
    if case.family == "correlated":
        checks = {
            "A0_equals_A1": _relation_holds(case.dfas["A0"], case.dfas["A1"], "equal"),
            "A2_complements_A0": _relation_holds(case.dfas["A2"], case.dfas["A0"], "complement"),
            "A0_subset_A3": _relation_holds(case.dfas["A0"], case.dfas["A3"], "subset"),
        }
        if not all(checks.values()):
            raise AssertionError(f"correlation validation failed for {case.case_id}")
        relations = checks

    density_validation = None
    if case.family == "product_density":
        analysis = ProductAnalysis.build(case.dfas, circuit)
        expected = int(case.parameters["expected_reachable_product_states"])
        density_validation = len(analysis.transitions)
        if density_validation != expected:
            raise AssertionError(f"product density invariant failed for {case.case_id}")

    return {
        "common_alphabet": True,
        "complete_transition_tables": all(
            len(dfa.transitions) == len(dfa.states)
            and all(len(row) == len(sigma) for row in dfa.transitions.values())
            for dfa in case.dfas.values()
        ),
        "trace_symbols_valid": True,
        "circuit_inputs_valid": True,
        "reachable_component_states": reachable_counts,
        "actual_gate_count": circuit.gate_count,
        "actual_depth": circuit.depth,
        "actual_observations": len(circuit.observed_components),
        "relations": relations,
        "validated_reachable_product_states": density_validation,
    }


def memory_case(kind: str, size: int, trace_length: int, seed: int) -> BenchmarkCase:
    """Construct one-component targets with prescribed rejecting-graph structure."""
    if kind == "bounded_path":
        sigma = ("a", "#")
        rejecting = tuple(f"r{i}" for i in range(max(1, size)))
        states = ("q0",) + rejecting + ("qf",)
        transitions = {state: {"a": "qf", "#": "qf"} for state in states}
        transitions["q0"] = {"a": rejecting[0], "#": "qf"}
        for i, state in enumerate(rejecting):
            transitions[state]["a"] = rejecting[i + 1] if i + 1 < len(rejecting) else "qf"
            transitions[state]["#"] = "qf"
        transitions["qf"] = {"a": "qf", "#": "qf"}
        trace = tuple("a" for _ in range(min(size, trace_length - 1))) + ("#",)
        trace += tuple("a" for _ in range(max(0, trace_length - len(trace))))
    elif kind == "dead_cycle":
        sigma = ("a", "#")
        states = ("q0", "dead", "qf")
        transitions = {
            "q0": {"a": "dead", "#": "qf"},
            "dead": {"a": "dead", "#": "dead"},
            "qf": {"a": "dead", "#": "dead"},
        }
        trace = tuple("a" for _ in range(trace_length))
    elif kind == "simple_cycles":
        sigma = ("a", "b", "#")
        count = max(1, size)
        cycles = tuple(f"c{i}" for i in range(count))
        states = cycles + ("qf", "dead")
        transitions = {state: {symbol: "dead" for symbol in sigma} for state in states}
        for i, state in enumerate(cycles):
            transitions[state]["a"] = state
            transitions[state]["b"] = cycles[i + 1] if i + 1 < count else "qf"
            transitions[state]["#"] = "qf"
        trace_list = []
        while len(trace_list) < trace_length - 1:
            trace_list.extend(("a", "a", "b"))
        trace = tuple(trace_list[: trace_length - 1] + ["#"])
    elif kind == "branching_cycle":
        sigma = ("a", "b", "#")
        states = ("q0", "qf", "dead")
        transitions = {
            "q0": {"a": "q0", "b": "q0", "#": "qf"},
            "qf": {"a": "dead", "b": "dead", "#": "dead"},
            "dead": {"a": "dead", "b": "dead", "#": "dead"},
        }
        rng = random.Random(seed)
        trace = tuple(rng.choice(("a", "b")) for _ in range(trace_length - 1)) + ("#",)
    else:
        raise ValueError(f"unknown memory family: {kind}")
    dfa = DFA("A0", sigma, states, states[0], frozenset({"qf"}), transitions)

    return BenchmarkCase(
        f"memory-{kind}-{size}-{seed}", "memory", "exact", seed,
        {"A0": dfa}, "A0", trace,
        {"kind": kind, "size": size, "trace_length": trace_length},
        f"memory-{kind}-{size}", "direct", "targeted_rejecting",
    )


def _pattern_dfa(name: str, pattern: tuple[str, ...], sigma: tuple[str, ...]) -> DFA:
    """DFA for words containing pattern as a substring."""
    m = len(pattern)
    states = tuple(f"{name.lower()}_{i}" for i in range(m + 1))
    transitions: dict[str, dict[str, str]] = {}

    for matched in range(m + 1):
        row = {}
        for symbol in sigma:
            if matched == m:
                row[symbol] = states[m]
                continue
            candidate = pattern[:matched] + (symbol,)
            next_match = 0
            for length in range(min(m, len(candidate)), -1, -1):
                if length == 0 or candidate[-length:] == pattern[:length]:
                    next_match = length
                    break
            row[symbol] = states[next_match]
        transitions[states[matched]] = row

    return DFA(name, sigma, states, states[0], frozenset({states[m]}), transitions)


def succinct_case(component_count: int, trace_length: int, seed: int) -> BenchmarkCase:
    sigma = ("#", "0", "1")
    width = max(1, math.ceil(math.log2(component_count)))
    bank = {}
    blocks = []

    for i in range(component_count):
        code = tuple(f"{i:0{width}b}")
        pattern = ("#",) + code
        name = f"A{i}"
        bank[name] = _pattern_dfa(name, pattern, sigma)
        blocks.extend(pattern)

    rng = random.Random(seed)
    tail = [rng.choice(sigma) for _ in range(max(0, trace_length - len(blocks)))]
    trace = tuple((blocks + tail)[:trace_length])
    expression = balanced_expression(tuple(bank), "&")

    return BenchmarkCase(
        f"succinct-{component_count}-{seed}", "succinctness", "analysis", seed,
        bank, expression, trace,
        {"component_count": component_count, "code_width": width, "trace_length": trace_length},
        f"succinct-{component_count}", "balanced_and", "frequent_acceptance",
    )


def default_cases() -> list[BenchmarkCase]:
    cases: list[BenchmarkCase] = []
    analysis_points = (
        (2, 4, 2, 2), (3, 4, 4, 4), (4, 3, 2, 6), (5, 2, 4, 8),
        (6, 2, 8, 10), (8, 2, 16, 12), (2, 16, 4, 8), (3, 8, 8, 10),
    )

    for seed in (17, 29, 37):
        for n, states, sigma_size, gates in analysis_points:
            density = (0.2, 0.5, 0.8)[(n + states + seed) % 3]
            accessible = (n + seed) % 2 == 1
            bank = random_bank(n, states, sigma_size, density, seed + n * 101 + states, accessible=accessible)
            expression = random_expression(tuple(bank), gates, seed + gates * 31)
            trace = random_trace(next(iter(bank.values())).alphabet, 256, seed + 7001)
            case_id = f"random-n{n}-q{states}-a{sigma_size}-s{seed}"
            cases.append(BenchmarkCase(
                case_id, "random", "analysis", seed, bank, expression, trace,
                {"component_count": n, "state_count": states, "alphabet_size": sigma_size,
                 "requested_gates": gates, "trace_length": 256,
                 "accessible": accessible, "accepting_density": density},
                f"random-n{n}-q{states}-a{sigma_size}-d{density}-acc{int(accessible)}-s{seed}",
                "random", "random",
            ))

    correlated_points = ((4, 8, 2), (6, 8, 4), (8, 16, 8), (12, 16, 16), (16, 8, 4))

    for seed in (41, 53):
        for n, states, sigma_size in correlated_points:
            bank = correlated_bank(n, states, sigma_size, seed + n)
            trace = random_trace(next(iter(bank.values())).alphabet, 512, seed + 4001)
            cases.append(BenchmarkCase(
                f"correlated-n{n}-q{states}-a{sigma_size}-s{seed}",
                "correlated", "analysis", seed, bank, correlated_expression(n), trace,
                {"component_count": n, "state_count": states, "alphabet_size": sigma_size,
                 "trace_length": 512, "accepting_density": 0.4},
                f"correlated-n{n}-q{states}-a{sigma_size}-s{seed}",
                "correlated", "random",
            ))

    for seed in (59, 71, 89):
        for shape, state_counts in (
            ("balanced", (4, 4, 4, 4)),
            ("heterogeneous", (2, 3, 4, 7)),
        ):
            bank = random_bank_sizes(state_counts, 4, 0.5, seed, accessible=True)
            trace = random_trace(next(iter(bank.values())).alphabet, 512, seed + 2001)
            expression = balanced_expression(tuple(bank), "|")
            cases.append(BenchmarkCase(
                f"bank-shape-{shape}-s{seed}", "bank_shape", "analysis", seed,
                bank, expression, trace,
                {"component_count": 4, "state_counts": list(state_counts),
                 "total_component_states": 16, "alphabet_size": 4,
                 "accepting_density": 0.5, "accessible": True,
                 "trace_length": 512, "bank_shape": shape},
                f"bank-shape-{shape}-s{seed}", "balanced_or", "random",
            ))

    for seed in (61, 73, 97):
        for groups, label in ((1, "low"), (2, "intermediate"), (4, "full")):
            n = 4
            q = 3
            bank = product_density_bank(n, q, groups)
            expression = balanced_expression(tuple(bank), "|")
            trace = random_trace(next(iter(bank.values())).alphabet, 512, seed)
            cases.append(BenchmarkCase(
                f"density-{label}-g{groups}-s{seed}", "product_density",
                "analysis", seed, bank, expression, trace,
                {"component_count": n, "state_count": q,
                 "independent_groups": groups, "density_class": label,
                 "expected_reachable_product_states": q ** groups,
                 "trace_length": 512},
                f"density-{label}-g{groups}", "balanced_or", "random",
            ))

    for seed in (103, 127, 149):
        bank = random_bank(6, 3, 4, 0.5, seed, accessible=True)
        trace = random_trace(next(iter(bank.values())).alphabet, 512, seed + 5000)
        for kind, expression in (
            ("balanced", balanced_expression(tuple(bank), "&")),
            ("deep", deep_expression(tuple(bank), "&")),
            ("shared", shared_expression(tuple(bank))),
            ("constant", "True"),
            ("direct", "A0"),
        ):
            cases.append(BenchmarkCase(
                f"circuit-{kind}-s{seed}", "circuit_shape", "analysis", seed,
                bank, expression, trace,
                {"component_count": 6, "state_count": 3, "alphabet_size": 4,
                 "accepting_density": 0.5, "accessible": True,
                 "trace_length": 512, "circuit_shape": kind},
                f"circuit-shape-bank-s{seed}", kind, "random",
            ))

    stress_points = (
        (1, 50, 8, 1024), (2, 50, 16, 4096), (4, 50, 8, 4096),
        (8, 50, 16, 4096), (1, 100, 16, 4096), (2, 100, 8, 4096),
        (4, 100, 16, 4096), (8, 100, 16, 4096),
    )

    for seed in (67, 79):
        for n, states, sigma_size, length in stress_points:
            bank = random_bank(n, states, sigma_size, 0.5, seed + n * 13 + states)
            expression = random_expression(tuple(bank), max(1, 2 * n), seed + 91)
            trace = random_trace(next(iter(bank.values())).alphabet, length, seed + length)
            cases.append(BenchmarkCase(
                f"stress-n{n}-q{states}-a{sigma_size}-l{length}-s{seed}",
                "stress",
                "analysis" if n <= 2 or (seed == 67 and n == 4 and states == 50) else "trace",
                seed, bank, expression, trace,
                {"component_count": n, "state_count": states, "alphabet_size": sigma_size,
                 "trace_length": length},
                f"stress-n{n}-q{states}-a{sigma_size}-s{seed}",
                "random", "random",
            ))

    for seed in (83, 97):
        for kind, sizes in (
            ("bounded_path", (2, 8, 16)), ("dead_cycle", (1,)),
            ("simple_cycles", (1, 2, 4)), ("branching_cycle", (1,)),
        ):
            for size in sizes:
                cases.append(memory_case(kind, size, 256, seed))

    for seed in (101, 113):
        for n in (2, 4, 6, 8):
            cases.append(succinct_case(n, 512, seed))

    return cases


def case_document(case: BenchmarkCase) -> dict[str, object]:
    first = next(iter(case.dfas.values()))

    return {
        "alphabet": list(first.alphabet),
        "automata": {
            name: {
                "states": list(dfa.states),
                "initial": dfa.initial,
                "accepting": sorted(dfa.accepting),
                "transitions": {state: dict(row) for state, row in dfa.transitions.items()},
            }
            for name, dfa in case.dfas.items()
        },
        "circuits": {"target": case.circuit_expression},
        "traces": {"input": list(case.trace)},
    }


def write_cases(cases: list[BenchmarkCase], directory: Path) -> list[dict[str, object]]:
    specifications = directory / "specs"
    specifications.mkdir(parents=True, exist_ok=True)
    manifest = []

    for case in cases:
        validation = validate_case(case)
        document = case_document(case)
        encoded = yaml.safe_dump(document, sort_keys=False, width=100)
        path = specifications / f"{case.case_id}.yaml"
        path.write_text(encoded, encoding="utf-8")
        manifest.append({
            "case_id": case.case_id,
            "family": case.family,
            "tier": case.tier,
            "seed": case.seed,
            "parameters": dict(case.parameters),
            "bank_id": case.bank_id or case.case_id,
            "circuit_kind": case.circuit_kind,
            "trace_kind": case.trace_kind,
            "schema_version": BENCHMARK_SCHEMA_VERSION,
            "generator_version": GENERATOR_VERSION,
            "validation": validation,
            "specification": str(path.relative_to(directory.parent)),
            "sha256": hashlib.sha256(encoded.encode()).hexdigest(),
        })

    active = {f"{case.case_id}.yaml" for case in cases}

    for path in specifications.glob("*.yaml"):
        if path.name not in active:
            path.unlink()

    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return manifest
