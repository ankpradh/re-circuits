"""YAML input format for DFA banks, circuits, and named traces."""

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import yaml

import recirc.constants as const
import recirc.strings as msg

from recirc.automata import DFA
from recirc.circuit import Circuit
from recirc.common import Word


@dataclass(frozen=True)
class Specification:
    alphabet: tuple[str, ...]
    dfas: Mapping[str, DFA]
    circuits: Mapping[str, Circuit]
    traces: Mapping[str, Word]


def load_specification(path: str | Path) -> Specification:
    """Load complete DFAs, using self-loops for omitted transitions."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    
    if not isinstance(data, dict):
        raise ValueError(msg.YAML_MAPPING_ERROR)
    
    alphabet = tuple(data[const.KEY_ALPHABET])
    dfas = {
        name: DFA(
            name=name,
            alphabet=alphabet,
            states=tuple(entry[const.KEY_STATES]),
            initial=entry[const.KEY_INITIAL],
            accepting=frozenset(entry[const.KEY_ACCEPTING]),
            transitions=entry.get(const.KEY_TRANSITIONS, {}),
        )
        for name, entry in data[const.KEY_AUTOMATA].items()
    }
    
    circuits = {
        name: Circuit(expression, dfas)
        for name, expression in data[const.KEY_CIRCUITS].items()
    }
    
    raw_traces = data.get(const.KEY_TRACES, {})
    if not isinstance(raw_traces, dict):
        raise ValueError(msg.TRACES_MAPPING_ERROR)
    
    traces = {}
    for name, events in raw_traces.items():
        if not isinstance(events, list):
            raise ValueError(msg.TRACE_EVENTS_ERROR.format(name=name))
        traces[name] = tuple(events)
    
    if any(symbol not in alphabet for trace in traces.values() for symbol in trace):
        raise ValueError(msg.TRACE_ALPHABET_ERROR)
    
    return Specification(alphabet, dfas, circuits, traces)
