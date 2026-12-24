"""Reachable synchronized product and acceptance-profile analyses."""

from collections import deque
from dataclasses import dataclass
from itertools import combinations
from typing import Iterable, Mapping

import recirc.constants as const
import recirc.strings as msg

from recirc.automata import DFA
from recirc.circuit import Circuit
from recirc.common import ProductState, Profile, Word
from recirc.memory import MemoryAnalysis


@dataclass(frozen=True)
class ProductAnalysis:
    """Explicit analysis of the reachable synchronized DFA product."""

    names: tuple[str, ...]
    alphabet: tuple[str, ...]
    initial: ProductState
    transitions: Mapping[ProductState, Mapping[str, ProductState]]
    profiles: Mapping[ProductState, Profile]
    profile_witnesses: Mapping[Profile, Word]
    circuit: Circuit

    @classmethod
    def build(cls, dfas: Mapping[str, DFA], circuit: Circuit) -> "ProductAnalysis":
        if not dfas:
            raise ValueError(msg.DFA_REQUIRED_ERROR)
        
        if set(dfas) != circuit.variables:
            raise ValueError(msg.DFA_NAMES_ERROR)
        
        names = tuple(dfas)
        machines = tuple(dfas.values())
        alphabet = machines[0].alphabet
        
        if any(set(dfa.alphabet) != set(alphabet) for dfa in machines):
            raise ValueError(msg.COMMON_ALPHABET_ERROR)
        
        initial = tuple(dfa.initial for dfa in machines)
        transitions: dict[ProductState, dict[str, ProductState]] = {}
        profiles: dict[ProductState, Profile] = {}
        witnesses: dict[Profile, Word] = {}
        queue = deque([(initial, const.EMPTY_WORD)])
        seen = {initial}
        
        while queue:
            state, word = queue.popleft()
            profiles[state] = tuple(
                component_state in dfa.accepting
                for dfa, component_state in zip(machines, state)
            )
            row: dict[str, ProductState] = {}
            for symbol in alphabet:
                successor = tuple(
                    dfa.step(component_state, symbol)
                    for dfa, component_state in zip(machines, state)
                )
                row[symbol] = successor
                successor_profile = tuple(
                    component_state in dfa.accepting
                    for dfa, component_state in zip(machines, successor)
                )
                witnesses.setdefault(successor_profile, word + (symbol,))
                if successor not in seen:
                    seen.add(successor)
                    queue.append((successor, word + (symbol,)))
            
            transitions[state] = row
        
        return cls(names, alphabet, initial, transitions, profiles, witnesses, circuit)

    def accepts(self, state: ProductState) -> bool:
        return self.circuit.evaluate(dict(zip(self.names, self.profiles[state])))

    def equivalent(self, other: Circuit) -> tuple[bool, Word | None]:
        if other.variables != self.circuit.variables:
            raise ValueError(msg.COMPARE_BANK_ERROR)
        
        for profile, word in self.profile_witnesses.items():
            values = dict(zip(self.names, profile))
            if self.circuit.evaluate(values) != other.evaluate(values):
                return False, word
        
        return True, None

    def sufficient(self, selected: Iterable[str]) -> bool:
        selected = frozenset(selected)
        
        if not selected <= set(self.names):
            raise ValueError(msg.SELECTED_COMPONENT_ERROR)
        
        indices = tuple(i for i, name in enumerate(self.names) if name in selected)
        values: dict[Profile, bool] = {}
        
        for profile in self.profile_witnesses:
            key = tuple(profile[i] for i in indices)
            result = self.circuit.evaluate(dict(zip(self.names, profile)))
            if key in values and values[key] != result:
                return False
            values[key] = result
        
        return True

    def minimum_support(self) -> tuple[str, ...]:
        for size in range(len(self.names) + 1):
            for selected in combinations(self.names, size):
                if self.sufficient(selected):
                    return selected
        
        raise AssertionError(msg.SUPPORT_ASSERTION)

    def buffer_bound(self) -> int | None:
        return MemoryAnalysis(self).buffer_bound()

    def memory_growth(self) -> tuple[str, int | None]:
        return MemoryAnalysis(self).memory_growth()
