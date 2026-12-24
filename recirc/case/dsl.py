"""Builders for component DFAs and case-study metadata."""

from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

from recirc.automata import DFA
from recirc.common import Word

DEAD = "X"
OTHER = "*"


def machine(name: str, sigma: Sequence[str], initial: str, accepting: Sequence[str], rows: Mapping[str, Mapping[str, str]]) -> DFA:
    """Build a complete DFA from compact rows."""
    sigma = tuple(sigma)
    states: list[str] = [initial]
    table: dict[str, dict[str, str]] = {}

    def note(state: str) -> None:
        if state not in states:
            states.append(state)

    for state, row in rows.items():
        note(state)
        listed: dict[str, str] = {}
        default = None
        for key, target in row.items():
            note(target)
            if key == OTHER:
                default = target
                continue
            for symbol in key.split():
                if symbol not in sigma:
                    raise ValueError(f"{name}: unknown symbol {symbol!r} in state {state}")
                if symbol in listed:
                    raise ValueError(f"{name}: duplicate symbol {symbol!r} in state {state}")
                listed[symbol] = target
        table[state] = {
            symbol: listed.get(symbol, state if default is None else default)
            for symbol in sigma
        }
    for state in states:
        table.setdefault(state, {symbol: state for symbol in sigma})
    for state in accepting:
        if state not in states:
            raise ValueError(f"{name}: unknown accepting state {state!r}")
    return DFA(name, sigma, tuple(states), initial, frozenset(accepting), table)


@dataclass(frozen=True)
class Requirement:
    """One component property and clause."""

    name: str
    dfa: DFA
    kind: str
    source: str
    summary: str


@dataclass(frozen=True)
class Policy:
    """A named Boolean combination."""

    name: str
    expression: str
    source: str
    summary: str


@dataclass
class CaseStudy:
    """A requirement bank, a policy family, workloads, and a size sweep."""

    key: str
    title: str
    sigma: tuple[str, ...]
    requirements: tuple[Requirement, ...]
    policies: tuple[Policy, ...]
    workload: Callable[[int, int], list[tuple[str, Word]]]
    sweep: Callable[[int], "CaseStudy"] | None = None
    sweep_label: str = ""
    sweep_values: tuple[int, ...] = ()
    sweep_policy: str = ""
    notes: tuple[str, ...] = field(default_factory=tuple)
    growth: tuple[tuple[str, str], ...] = ()

    @property
    def bank(self) -> dict[str, DFA]:
        return {requirement.name: requirement.dfa for requirement in self.requirements}


def derive(name: str, sigma: Sequence[str], initial: object, step: Callable[[object, str], object], accepting: Callable[[object], bool]) -> DFA:
    """Build the reachable DFA of a step function over hashable states."""
    sigma = tuple(sigma)
    ids: dict[object, str] = {}
    order: list[object] = []

    def ident(state: object) -> str:
        if state not in ids:
            ids[state] = DEAD if state == DEAD else f"q{len(ids)}"
            order.append(state)
        return ids[state]

    ident(initial)
    table: dict[str, dict[str, str]] = {}
    index = 0
    while index < len(order):
        state = order[index]
        index += 1
        row = {}
        for symbol in sigma:
            target = DEAD if state == DEAD else step(state, symbol)
            row[symbol] = ident(target)
        table[ids[state]] = row
    
    accept = frozenset(ids[s] for s in order if s != DEAD and accepting(s))
    return DFA(name, sigma, tuple(ids[s] for s in order), ids[initial], accept, table)


def window(name: str, sigma: Sequence[str], counted: set[str], width: int, limit: int, tick: str = "tick", reset: set[str] = frozenset()) -> DFA:
    """At most ``limit`` counted events in any ``width`` consecutive tick buckets."""

    def step(state, symbol):
        if symbol in reset:
            return (0,) * width
        if symbol == tick:
            return state[1:] + (0,)
        if symbol in counted:
            if sum(state) + 1 > limit:
                return DEAD
            return state[:-1] + (state[-1] + 1,)
        return state

    return derive(name, sigma, (0,) * width, step, lambda s: True)
