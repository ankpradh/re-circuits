"""Offline analysis, support search, and circuit synthesis."""

import time

from collections import deque
from dataclasses import dataclass
from itertools import combinations, product
from typing import Mapping

from recirc.automata import DFA
from recirc.circuit import Circuit
from recirc.common import ProductState, Profile, Word
from recirc.product import ProductAnalysis


class AnalysisLimitExceeded(RuntimeError):
    def __init__(self, reason: str, limit: int | float, explored_states: int, explored_transitions: int) -> None:
        self.reason = reason
        self.limit = limit
        self.explored_states = explored_states
        self.explored_transitions = explored_transitions
        super().__init__(
            f"reachable product exceeded {reason} limit {limit} "
            f"after {explored_states} states and {explored_transitions} transitions"
        )


@dataclass(frozen=True)
class ProductMetrics:
    analysis: ProductAnalysis
    explored_transitions: int


def capped_product(dfas: Mapping[str, DFA], circuit: Circuit, state_limit: int, time_limit_seconds: float | None = None, *, backend: str = "reference") -> ProductMetrics:
    if not dfas:
        raise ValueError("a product requires at least one DFA")

    if set(dfas) != circuit.variables:
        raise ValueError("DFA names must match the circuit inputs")

    names = tuple(dfas)
    machines = tuple(dfas.values())
    sigma = machines[0].alphabet
    if any(set(dfa.alphabet) != set(sigma) for dfa in machines):
        raise ValueError("all component DFAs must use the same alphabet")

    if backend == "vectorized":
        from recirc import vectorized as engine

        try:
            result = engine.explore(engine.Bank.compile(dict(dfas)), state_limit, float("inf") if time_limit_seconds is None else time_limit_seconds)
        except engine.Limit as exc:
            raise AnalysisLimitExceeded(exc.reason, state_limit if exc.reason == "state" else time_limit_seconds, exc.states, 0) from exc

        tuples = [tuple(d.states[int(i)] for d, i in zip(machines, row)) for row in result.digits]
        transitions = {
            tuples[i]: {a: tuples[int(result.succ[i, j])] for j, a in enumerate(sigma)}
            for i in range(len(tuples))
        }
        profiles = {s: tuple(q in d.accepting for q, d in zip(s, machines)) for s in tuples}
        paths = {tuples[0]: ()}
        queue = deque([tuples[0]])
        witnesses = {}

        while queue:
            state = queue.popleft()
            for a, successor in transitions[state].items():
                word = paths[state] + (a,)
                witnesses.setdefault(profiles[successor], word)
                if successor not in paths:
                    paths[successor] = word
                    queue.append(successor)

        return ProductMetrics(ProductAnalysis(names, sigma, tuples[0], transitions, profiles, witnesses, circuit), len(tuples) * len(sigma))

    if backend != "reference":
        raise ValueError(f"unknown backend: {backend}")

    deadline = time.perf_counter() + time_limit_seconds if time_limit_seconds is not None else None
    initial = tuple(dfa.initial for dfa in machines)
    queue = deque([initial])
    seen = {initial}
    parent: dict[ProductState, tuple[ProductState, str] | None] = {initial: None}
    transitions: dict[ProductState, dict[str, ProductState]] = {}
    profiles: dict[ProductState, Profile] = {}
    witnesses: dict[Profile, Word] = {}
    transition_count = 0

    def word_to(state: ProductState) -> Word:
        reverse = []
        while parent[state] is not None:
            predecessor, symbol = parent[state]
            reverse.append(symbol)
            state = predecessor
        return tuple(reversed(reverse))

    while queue:
        if deadline is not None and time.perf_counter() >= deadline:
            raise AnalysisLimitExceeded("time", time_limit_seconds, len(seen), transition_count)

        state = queue.popleft()
        profiles[state] = tuple(component in dfa.accepting for dfa, component in zip(machines, state))
        row = {}
        
        for symbol in sigma:
            successor = tuple(dfa.step(component, symbol) for dfa, component in zip(machines, state))
            row[symbol] = successor
            transition_count += 1
            if successor not in seen:
                if len(seen) >= state_limit:
                    raise AnalysisLimitExceeded("state", state_limit, len(seen), transition_count)
                
                seen.add(successor)
                parent[successor] = (state, symbol)
                queue.append(successor)
            
            profile = tuple(component in dfa.accepting for dfa, component in zip(machines, successor))
            if profile not in witnesses:
                witnesses[profile] = word_to(state) + (symbol,)
        
        transitions[state] = row

    analysis = ProductAnalysis(names, sigma, initial, transitions, profiles, witnesses, circuit)
    return ProductMetrics(analysis, transition_count)


def target_dfa(product: ProductAnalysis) -> DFA:
    identifiers = {state: f"p{i}" for i, state in enumerate(product.transitions)}
    transitions = {
        identifiers[state]: {symbol: identifiers[successor] for symbol, successor in row.items()}
        for state, row in product.transitions.items()
    }
    accepting = frozenset(identifiers[state] for state in product.transitions if product.accepts(state))
    return DFA("target", product.alphabet, tuple(identifiers.values()), identifiers[product.initial], accepting, transitions)


def minimize_dfa(dfa: DFA, *, backend: str = "reference", time_limit_seconds: float | None = None) -> tuple[int, Mapping[str, int]]:
    """Return the number of Myhill--Nerode classes and a state-to-class map."""
    if backend == "vectorized":
        from recirc import vectorized as engine

        bank = engine.Bank.compile({dfa.name: dfa})
        try:
            classes, count = engine.minimize(bank.tables[0], bank.accepting[0], float("inf") if time_limit_seconds is None else time_limit_seconds)
        except engine.Limit as exc:
            raise AnalysisLimitExceeded("minimize-time", time_limit_seconds, exc.states, 0) from exc

        return count, dict(zip(dfa.states, map(int, classes)))

    if backend != "reference":
        raise ValueError(f"unknown backend: {backend}")

    started = time.perf_counter()
    accepting = set(dfa.accepting)
    rejecting = set(dfa.states) - accepting
    blocks = [block for block in (accepting, rejecting) if block]
    changed = True

    while changed:
        if time_limit_seconds is not None and time.perf_counter() - started > time_limit_seconds:
            raise AnalysisLimitExceeded("minimize-time", time_limit_seconds, len(dfa.states), 0)

        changed = False
        class_of = {state: i for i, block in enumerate(blocks) for state in block}
        refined = []

        for block in blocks:
            groups: dict[tuple[int, ...], set[str]] = {}

            for state in block:
                signature = tuple(class_of[dfa.transitions[state][symbol]] for symbol in dfa.alphabet)
                groups.setdefault(signature, set()).add(state)

            refined.extend(groups.values())
            changed |= len(groups) > 1

        blocks = refined

    class_of = {state: i for i, block in enumerate(blocks) for state in block}
    return len(blocks), class_of


def quotient_dfa(dfa: DFA, name: str | None = None, *, backend: str = "reference") -> DFA:
    """Return the reachable minimal quotient of a DFA."""
    _, class_of = minimize_dfa(dfa, backend=backend)
    class_ids = tuple(sorted(set(class_of.values())))
    states = tuple(f"m{index}" for index in class_ids)
    representative = {index: next(state for state in dfa.states if class_of[state] == index) for index in class_ids}
    transitions = {
        f"m{index}": {symbol: f"m{class_of[dfa.transitions[representative[index]][symbol]]}" for symbol in dfa.alphabet}
        for index in class_ids
    }
    accepting = frozenset(f"m{class_of[state]}" for state in dfa.accepting)
    return DFA(name or f"{dfa.name}_min", dfa.alphabet, states, f"m{class_of[dfa.initial]}", accepting, transitions)


@dataclass(frozen=True)
class GraphMetrics:
    rejecting_states: int
    rejecting_edges: int
    live_rejecting_states: int
    live_rejecting_edges: int
    live_cyclic_components: int
    live_nonsimple_cyclic_components: int


def graph_metrics(product_analysis: ProductAnalysis) -> GraphMetrics:
    """Count states, edges, and cycles in the rejecting and live rejecting graphs."""
    from recirc.memory import MemoryAnalysis

    memory = MemoryAnalysis(product_analysis)
    rejecting = memory.rejecting_graph()
    live = memory.rejecting_graph(live_only=True)
    components = memory._components(live)
    cyclic = [group for group in components if len(group) > 1 or any(state in live[state] for state in group)]
    nonsimple = 0

    for group in cyclic:
        if any(sum(target in group for target in live[state]) != 1 for state in group):
            nonsimple += 1

    return GraphMetrics(
        rejecting_states=len(rejecting),
        rejecting_edges=sum(map(len, rejecting.values())),
        live_rejecting_states=len(live),
        live_rejecting_edges=sum(map(len, live.values())),
        live_cyclic_components=len(cyclic),
        live_nonsimple_cyclic_components=nonsimple,
    )


def future_live_states(dfa: DFA) -> set[str]:
    """States from which some nonempty word leads to acceptance."""
    reverse = {state: [] for state in dfa.states}

    for state, row in dfa.transitions.items():
        for successor in row.values():
            reverse[successor].append(state)

    can_reach_accepting = set(dfa.accepting)
    queue = deque(dfa.accepting)

    while queue:
        for predecessor in reverse[queue.popleft()]:
            if predecessor not in can_reach_accepting:
                can_reach_accepting.add(predecessor)
                queue.append(predecessor)

    return {state for state in dfa.states if any(successor in can_reach_accepting for successor in dfa.transitions[state].values())}


def residual_counts(dfa: DFA, max_h: int, *, budget: int | None = None) -> list[dict[str, int]]:
    """Count residual descriptions for pending length at most h.

    Live words are paired with their state's nonempty-continuation class.
    Dead words share one class because no continuation can release them.
    """
    _, right_classes = minimize_dfa(dfa)
    plus_signatures = {state: tuple(right_classes[dfa.transitions[state][symbol]] for symbol in dfa.alphabet) for state in dfa.states}
    signature_ids = {signature: i for i, signature in enumerate(sorted(set(plus_signatures.values())))}
    plus_class = {state: signature_ids[signature] for state, signature in plus_signatures.items()}
    live = future_live_states(dfa)

    reachable = {dfa.initial}
    frontier = {dfa.initial}

    while frontier:
        following = {dfa.transitions[state][symbol] for state in frontier for symbol in dfa.alphabet} - reachable
        reachable |= following
        frontier = following

    release_states = {dfa.initial} | (reachable & set(dfa.accepting))

    current: set[tuple[Word, str]] = {((), state) for state in release_states}
    classes: set[object] = set()
    rows = []

    for length in range(max_h + 1):
        for word, state in current:
            if state in live:
                classes.add((word, plus_class[state]))
            else:
                classes.add("dead")

        count = len(classes)
        rows.append({
            "h": length,
            "residual_states": count,
            "state_bits": 0 if count <= 1 else (count - 1).bit_length(),
        })
        if length == max_h:
            break

        following = set()
        for word, state in current:
            if state not in live:
                continue
            for symbol in dfa.alphabet:
                successor = dfa.transitions[state][symbol]
                if successor not in dfa.accepting:
                    following.add((word + (symbol,), successor))
                    if budget is not None and len(following) > budget:
                        return rows

        current = following

    return rows


def difference_sets(product: ProductAnalysis) -> list[frozenset[int]]:
    profiles = list(product.profile_witnesses)
    labels = [product.circuit.evaluate(dict(zip(product.names, profile))) for profile in profiles]
    constraints = set()

    for i, left in enumerate(profiles):
        for right, right_label in zip(profiles[i + 1 :], labels[i + 1 :]):
            if labels[i] != right_label:
                constraints.add(frozenset(index for index, pair in enumerate(zip(left, right)) if pair[0] != pair[1]))

    return sorted(constraints, key=lambda item: (len(item), tuple(item)))


def minimum_support(product: ProductAnalysis) -> tuple[tuple[str, ...], int]:
    constraints = difference_sets(product)
    if not constraints:
        return (), 0

    best: set[int] | None = None
    nodes = 0

    def search(selected: set[int], remaining: list[frozenset[int]]) -> None:
        nonlocal best, nodes
        nodes += 1
        if best is not None and len(selected) >= len(best):
            return

        uncovered = [edge for edge in remaining if selected.isdisjoint(edge)]
        if not uncovered:
            best = set(selected)
            return

        edge = min(uncovered, key=len)
        for index in sorted(edge):
            search(selected | {index}, uncovered)

    search(set(), constraints)
    assert best is not None

    return tuple(product.names[index] for index in sorted(best)), nodes


def ordinary_support(circuit: Circuit) -> tuple[str, ...]:
    names = tuple(sorted(circuit.variables))
    essential = []

    for index, name in enumerate(names):
        others = names[:index] + names[index + 1 :]
        for bits in range(1 << len(others)):
            values = {other: bool(bits & (1 << j)) for j, other in enumerate(others)}
            values[name] = False
            low = circuit.evaluate(values)
            values[name] = True
            if circuit.evaluate(values) != low:
                essential.append(name)
                break

    return tuple(essential)


@dataclass(frozen=True)
class SynthesisResult:
    gates: int | None
    explored_states: int
    status: str
    expression: str | None
    states_by_gate: tuple[int, ...]
    generated_candidates: int


def synthesize_examples(names: tuple[str, ...], profiles: tuple[Profile, ...], labels: tuple[bool, ...], max_gates: int, state_limit: int, time_limit_seconds: float | None = None) -> SynthesisResult:
    """Synthesize a least-gate DAG consistent with the supplied profiles."""
    if not profiles:
        return SynthesisResult(0, 1, "complete", "False", (1,), 0)

    deadline = time.perf_counter() + time_limit_seconds if time_limit_seconds is not None else None
    width = len(profiles)
    full_mask = (1 << width) - 1
    target_mask = sum(int(value) << i for i, value in enumerate(labels))
    initial = {0: "False", full_mask: "True"}

    for index, name in enumerate(names):
        mask = sum(int(profile[index]) << i for i, profile in enumerate(profiles))
        initial.setdefault(mask, name)

    start = frozenset(initial)
    if target_mask in start:
        return SynthesisResult(0, 1, "complete", initial[target_mask], (1,), 0)

    frontier = {start: initial}
    seen = {start}
    explored = 1
    generated = 0
    levels = [1]

    for gates in range(1, max_gates + 1):
        following = {}
        for available, expressions in frontier.items():
            if deadline is not None and time.perf_counter() >= deadline:
                return SynthesisResult(None, explored, "time_limit", None, tuple(levels), generated)

            values = tuple(sorted(available))
            candidates = {full_mask ^ value: f"~({expressions[value]})" for value in values}

            for i, left in enumerate(values):
                for right in values[i:]:
                    candidates.setdefault(left & right, f"({expressions[left]} & {expressions[right]})")
                    candidates.setdefault(left | right, f"({expressions[left]} | {expressions[right]})")

            for result in sorted(candidates.keys() - available):
                generated += 1
                state = frozenset((*available, result))
                if target_mask in state:
                    return SynthesisResult(gates, explored + 1, "complete", candidates[result], tuple((*levels, len(following) + 1)), generated)

                if state not in seen:
                    if len(seen) >= state_limit:
                        return SynthesisResult(None, explored, "state_limit", None, tuple(levels), generated)

                    seen.add(state)
                    following[state] = expressions | {result: candidates[result]}

        explored += len(following)
        levels.append(len(following))
        frontier = following

    return SynthesisResult(None, explored, "gate_limit", None, tuple(levels), generated)


def exact_gate_count(product: ProductAnalysis, max_gates: int = 5, state_limit: int = 100000, time_limit_seconds: float | None = None) -> SynthesisResult:
    """Find the least shared-DAG gate count on all reached profiles."""
    profiles = tuple(product.profile_witnesses)
    labels = tuple(product.circuit.evaluate(dict(zip(product.names, profile))) for profile in profiles)
    return synthesize_examples(product.names, profiles, labels, max_gates, state_limit, time_limit_seconds)


def ordinary_gate_count(circuit: Circuit, max_gates: int = 5, state_limit: int = 100000, time_limit_seconds: float | None = None) -> SynthesisResult:
    """Find the least gate count on the full Boolean cube."""
    names = tuple(sorted(circuit.variables))
    profiles = tuple(product((False, True), repeat=len(names)))
    labels = tuple(circuit.evaluate(dict(zip(names, profile))) for profile in profiles)
    return synthesize_examples(names, profiles, labels, max_gates, state_limit, time_limit_seconds)


@dataclass(frozen=True)
class SupportGatePoint:
    support: tuple[str, ...]
    observations: int
    gates: int
    depth: int
    expression: str


@dataclass(frozen=True)
class SupportGateFrontier:
    points: tuple[SupportGatePoint, ...]
    complete: bool
    incomplete_searches: int

    def __iter__(self):
        return iter(self.points)

    def __bool__(self):
        return bool(self.points)


def support_gate_frontier(product_analysis: ProductAnalysis, max_gates: int, state_limit: int, time_limit_seconds: float | None = None) -> SupportGateFrontier:
    """Compute nondominated observation/gate costs on reached profiles."""
    full_profiles = tuple(product_analysis.profile_witnesses)
    full_labels = tuple(product_analysis.circuit.evaluate(dict(zip(product_analysis.names, profile))) for profile in full_profiles)
    points = []
    incomplete = 0

    for size in range(len(product_analysis.names) + 1):
        for selected in combinations(range(len(product_analysis.names)), size):
            projected: dict[Profile, bool] = {}
            sufficient = True

            for profile, label in zip(full_profiles, full_labels):
                key = tuple(profile[index] for index in selected)
                if key in projected and projected[key] != label:
                    sufficient = False
                    break
                projected[key] = label

            if not sufficient:
                continue

            names = tuple(product_analysis.names[index] for index in selected)
            profiles = tuple(projected)
            labels = tuple(projected[profile] for profile in profiles)
            result = synthesize_examples(names, profiles, labels, max_gates, state_limit, time_limit_seconds)
            if result.status != "complete" or result.expression is None:
                incomplete += 1
                continue

            candidate = Circuit(result.expression, names)
            points.append(SupportGatePoint(names, len(names), int(result.gates), candidate.depth, result.expression))

    nondominated = [
        point for point in points
        if not any(
            other.observations <= point.observations
            and other.gates <= point.gates
            and (other.observations < point.observations or other.gates < point.gates)
            for other in points
        )
    ]
    points = tuple(sorted(nondominated, key=lambda point: (point.observations, point.gates, point.depth, point.support)))
    return SupportGateFrontier(points, incomplete == 0, incomplete)


@dataclass(frozen=True)
class CegisResult:
    synthesis: SynthesisResult
    equivalence_queries: int
    counterexamples: int
    longest_witness: int
    counterexample_profiles: tuple[Profile, ...]
    witness_lengths: tuple[int, ...]


def cegis_synthesis(product: ProductAnalysis, max_gates: int = 5, state_limit: int = 100000, time_limit_seconds: float | None = None) -> CegisResult:
    """Refine profiles until the synthesized circuit agrees on R+."""
    all_profiles = tuple(product.profile_witnesses)
    examples: list[Profile] = [all_profiles[0]] if all_profiles else []
    queries = 0
    counterexamples = 0
    longest_witness = 0
    returned_profiles = []
    witness_lengths = []

    while True:
        labels = tuple(product.circuit.evaluate(dict(zip(product.names, profile))) for profile in examples)
        result = synthesize_examples(product.names, tuple(examples), labels, max_gates, state_limit, time_limit_seconds)
        if result.status != "complete" or result.expression is None:
            return CegisResult(result, queries, counterexamples, longest_witness, tuple(returned_profiles), tuple(witness_lengths))

        candidate = Circuit(result.expression, product.names)
        equivalent, witness = product.equivalent(candidate)
        queries += 1
        if equivalent:
            return CegisResult(result, queries, counterexamples, longest_witness, tuple(returned_profiles), tuple(witness_lengths))

        assert witness is not None
        profile = next(profile for profile, word in product.profile_witnesses.items() if word == witness)
        if profile in examples:
            raise AssertionError("equivalence checker repeated a counterexample")

        examples.append(profile)
        returned_profiles.append(profile)
        witness_lengths.append(len(witness))
        counterexamples += 1
        longest_witness = max(longest_witness, len(witness))
