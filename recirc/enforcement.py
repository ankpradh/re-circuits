"""Component delay enforcers with a black-box combiner."""

from dataclasses import dataclass
from typing import Iterable, Mapping, Protocol

import recirc.constants as const
import recirc.strings as msg

from recirc.automata import DFA
from recirc.circuit import Circuit
from recirc.common import Profile, Word


class ReleasingComponent(Protocol):
    """A component generates a current release after processing an event."""

    def step(self, symbol: str) -> Word: ...


@dataclass(frozen=True)
class ReleaseStep:
    event: str
    component_releases: tuple[Word, ...]
    profile: Profile
    circuit_value: bool
    release: Word
    output: Word
    pending: Word


class DFAEnforcer:
    """Delay enforcer for one DFA."""

    def __init__(self, dfa: DFA) -> None:
        self.dfa = dfa
        self.state = dfa.initial
        self.pending: Word = const.EMPTY_WORD

    def step(self, symbol: str) -> Word:
        self.state = self.dfa.step(self.state, symbol)
        self.pending += (symbol,)
        if self.state in self.dfa.accepting:
            block, self.pending = self.pending, const.EMPTY_WORD
            return block
        
        return const.EMPTY_WORD


class CircuitEnforcer:
    """Online combiner deciding from release records."""

    def __init__(self, components: Mapping[str, ReleasingComponent], circuit: Circuit) -> None:
        if not components:
            raise ValueError(msg.COMPONENT_REQUIRED_ERROR)
        
        if set(components) != circuit.variables:
            raise ValueError(msg.COMPONENT_NAMES_ERROR)
        
        self.names = tuple(components)
        self.components = tuple(components.values())
        self.circuit = circuit
        self.pending: Word = const.EMPTY_WORD
        self.output: Word = const.EMPTY_WORD

    @classmethod
    def from_dfas(cls, dfas: Mapping[str, DFA], circuit: Circuit, *, backend: str = "reference") -> "CircuitEnforcer":
        if backend == "vectorized":
            return VectorizedEnforcer(dfas, circuit)
        if backend != "reference":
            raise ValueError(f"unknown backend: {backend}")
        return cls({name: DFAEnforcer(dfa) for name, dfa in dfas.items()}, circuit)

    def step(self, symbol: str) -> ReleaseStep:
        blocks = tuple(component.step(symbol) for component in self.components)
        return self._release(symbol, blocks)

    def _release(self, symbol: str, blocks: tuple[Word, ...]) -> ReleaseStep:
        profile = tuple(bool(block) for block in blocks)
        decision = self.circuit.evaluate(dict(zip(self.names, profile)))
        
        self.pending += (symbol,)
        block: Word = const.EMPTY_WORD
        
        if decision:
            block, self.pending = self.pending, const.EMPTY_WORD
            self.output += block
        
        return ReleaseStep(symbol, blocks, profile, decision, block, self.output, self.pending)

    def run(self, word: Iterable[str]) -> tuple[ReleaseStep, ...]:
        return tuple(self.step(symbol) for symbol in word)


class VectorizedEnforcer(CircuitEnforcer):
    """Same release protocol with vectorized transitions across components."""

    def __init__(self, dfas: Mapping[str, DFA], circuit: Circuit):
        from recirc.vectorized import VectorizedStates
        super().__init__({n: DFAEnforcer(d) for n, d in dfas.items()}, circuit)
        self.states = VectorizedStates(dfas)
        self.component_pending = [[] for _ in dfas]

    def step(self, symbol: str) -> ReleaseStep:
        blocks = []
        for pending, accepted in zip(self.component_pending, self.states.step(symbol)):
            pending.append(symbol)
            blocks.append(tuple(pending) if accepted else ())
            if accepted:
                pending.clear()
        return self._release(symbol, tuple(blocks))


class DirectEnforcer:
    """Reference enforcer for evaluating a target on component DFA states."""

    def __init__(self, dfas: Mapping[str, DFA], circuit: Circuit) -> None:
        if not dfas:
            raise ValueError(msg.COMPONENT_REQUIRED_ERROR)
        
        if set(dfas) != circuit.variables:
            raise ValueError(msg.COMPONENT_NAMES_ERROR)
        
        self.names = tuple(dfas)
        self.dfas = tuple(dfas.values())
        self.states = tuple(dfa.initial for dfa in self.dfas)
        self.circuit = circuit
        self.pending: Word = const.EMPTY_WORD
        self.output: Word = const.EMPTY_WORD

    def step(self, symbol: str) -> Word:
        self.states = tuple(dfa.step(state, symbol) for dfa, state in zip(self.dfas, self.states))
        self.pending += (symbol,)
        values = {
            name: state in dfa.accepting
            for name, dfa, state in zip(self.names, self.dfas, self.states)
        }
        
        if self.circuit.evaluate(values):
            block, self.pending = self.pending, const.EMPTY_WORD
            self.output += block
            return block
        
        return const.EMPTY_WORD

    def run(self, word: Iterable[str]) -> tuple[Word, ...]:
        return tuple(self.step(symbol) for symbol in word)
