"""Complete DFA model."""

from dataclasses import dataclass
from typing import Iterable, Mapping

import recirc.constants as const
import recirc.strings as msg


@dataclass(frozen=True)
class DFA:
    name: str
    alphabet: tuple[str, ...]
    states: tuple[str, ...]
    initial: str
    accepting: frozenset[str]
    transitions: Mapping[str, Mapping[str, str]]

    def __post_init__(self) -> None:
        symbols = set(self.alphabet)
        states = set(self.states)
        
        if not self.alphabet or len(symbols) != len(self.alphabet):
            raise ValueError(msg.DFA_ALPHABET_ERROR.format(name=self.name))
        
        if any(not isinstance(x, str) or not x for x in self.alphabet):
            raise ValueError(msg.DFA_SYMBOL_ERROR.format(name=self.name))
        
        if not self.states or len(states) != len(self.states):
            raise ValueError(msg.DFA_STATES_ERROR.format(name=self.name))
        
        if self.initial not in states or not self.accepting <= states:
            raise ValueError(msg.DFA_INITIAL_ERROR.format(name=self.name))
        
        if not set(self.transitions) <= states:
            raise ValueError(msg.DFA_ROW_ERROR.format(name=self.name))
        
        completed: dict[str, dict[str, str]] = {}
        for state in self.states:
            row = self.transitions.get(state, {})
            
            if not set(row) <= symbols or not set(row.values()) <= states:
                raise ValueError(msg.DFA_TRANSITION_ERROR.format(name=self.name, state=state))
            
            completed[state] = {
                symbol: row.get(symbol, state) for symbol in self.alphabet
            }
        
        object.__setattr__(self, const.KEY_TRANSITIONS, completed)

    def step(self, state: str, symbol: str) -> str:
        if symbol not in self.alphabet:
            raise ValueError(msg.DFA_INPUT_ERROR.format(name=self.name, symbol=symbol))
        
        return self.transitions[state][symbol]

    def accepts(self, word: Iterable[str]) -> bool:
        state = self.initial
        
        for symbol in word:
            state = self.step(state, symbol)
        
        return state in self.accepting
