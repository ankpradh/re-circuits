"""Boolean circuit DAGs built from expressions or explicit gate definitions."""

import ast
from dataclasses import dataclass
from typing import Iterable, Mapping

import recirc.constants as const
import recirc.strings as msg


@dataclass(frozen=True)
class VariableRef:
    name: str


@dataclass(frozen=True)
class ConstantRef:
    value: bool


@dataclass(frozen=True)
class GateRef:
    index: int


NodeRef = VariableRef | ConstantRef | GateRef


@dataclass(frozen=True)
class Gate:
    op: str
    inputs: tuple[NodeRef, ...]


class _GateBuilder:
    def __init__(self) -> None:
        self.gates: list[Gate] = []
        self.indices: dict[Gate, GateRef] = {}

    def add(self, op: str, inputs: tuple[NodeRef, ...]) -> GateRef:
        gate = Gate(op, inputs)
        
        if gate not in self.indices:
            self.indices[gate] = GateRef(len(self.gates))
            self.gates.append(gate)
        
        return self.indices[gate]


class Circuit:
    """A shared Boolean DAG over component names and Boolean constants.

    An expression is parsed using ~, &, and | with Python's bitwise precedence.
    Calls and other Python syntax are never evaluated.
    """

    def __init__(self, definition: str | Mapping[str, object], variables: Iterable[str]) -> None:
        self.variables = frozenset(variables)
        builder = _GateBuilder()
        
        if isinstance(definition, str):
            self.expression = definition
            
            try:
                tree = ast.parse(definition, mode="eval").body
            except SyntaxError as exc:
                raise ValueError(msg.CIRCUIT_EXPRESSION_ERROR.format(expression=definition)) from exc
            
            self.output = self._from_expression(tree, builder)
        
        elif isinstance(definition, Mapping):
            self.output = self._from_dag(definition, builder)
            self.expression = msg.DAG_DESCRIPTION.format(output=definition[const.KEY_OUTPUT])
        
        else:
            raise ValueError(msg.CIRCUIT_DEFINITION_ERROR)
        
        self.gates = tuple(builder.gates)
        self.gate_count = len(self.gates)
        depths: list[int] = []

        def depth(ref: NodeRef) -> int:
            return depths[ref.index] if isinstance(ref, GateRef) else 0

        for gate in self.gates:
            depths.append(1 + max(depth(ref) for ref in gate.inputs))
        
        self.depth = depth(self.output)
        inputs = {
            ref.name
            for gate in self.gates
            for ref in gate.inputs
            if isinstance(ref, VariableRef)
        }
        
        if isinstance(self.output, VariableRef):
            inputs.add(self.output.name)
        
        self.observed_components = frozenset(inputs)

    def _from_expression(self, node: ast.expr, builder: _GateBuilder) -> NodeRef:
        if isinstance(node, ast.Name) and node.id in self.variables:
            return VariableRef(node.id)
        
        if isinstance(node, ast.Constant) and type(node.value) is bool:
            return ConstantRef(node.value)
        
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
            return builder.add(const.OP_NOT, (self._from_expression(node.operand, builder),))
        
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.BitAnd, ast.BitOr)):
            op = const.OP_AND if isinstance(node.op, ast.BitAnd) else const.OP_OR
            return builder.add(
                op,
                (
                    self._from_expression(node.left, builder),
                    self._from_expression(node.right, builder),
                ),
            )
        
        raise ValueError(msg.CIRCUIT_SYNTAX_ERROR.format(node=ast.dump(node)))

    def _from_dag(self, definition: Mapping[str, object], builder: _GateBuilder) -> NodeRef:
        if set(definition) != {const.KEY_GATES, const.KEY_OUTPUT}:
            raise ValueError(msg.DAG_FORMAT_ERROR)
        
        gates = definition[const.KEY_GATES]
        
        if not isinstance(gates, Mapping):
            raise ValueError(msg.DAG_GATES_ERROR)
        
        for name in gates:
            if (
                not isinstance(name, str)
                or not name
                or name in self.variables
                or name in {"True", "False"}
            ):
                raise ValueError(msg.DAG_GATE_NAME_ERROR.format(name=name))
        
        resolved: dict[str, GateRef] = {}
        visiting: set[str] = set()

        def resolve(ref: object) -> NodeRef:
            if type(ref) is bool:
                return ConstantRef(ref)
            
            if isinstance(ref, str):
                if ref in self.variables:
                    return VariableRef(ref)
                
                if ref in gates:
                    return build(ref)
            
            raise ValueError(msg.DAG_REFERENCE_ERROR.format(name=ref))

        def build(name: str) -> GateRef:
            if name in resolved:
                return resolved[name]
            
            if name in visiting:
                raise ValueError(msg.DAG_CYCLE_ERROR.format(name=name))
            
            entry = gates[name]
            
            if not isinstance(entry, Mapping) or set(entry) != {
                const.KEY_OP,
                const.KEY_INPUTS,
            }:
                raise ValueError(msg.DAG_GATE_ERROR.format(name=name))
            
            op = entry[const.KEY_OP]
            raw_inputs = entry[const.KEY_INPUTS]
            
            if not isinstance(op, str) or op not in {
                const.OP_NOT,
                const.OP_AND,
                const.OP_OR,
            }:
                raise ValueError(msg.DAG_OPERATOR_ERROR.format(name=name, op=op))
            
            expected = 1 if op == const.OP_NOT else 2
            
            if not isinstance(raw_inputs, list) or len(raw_inputs) != expected:
                raise ValueError(msg.DAG_ARITY_ERROR.format(name=name))
            
            visiting.add(name)
            inputs = tuple(resolve(ref) for ref in raw_inputs)
            visiting.remove(name)
            resolved[name] = builder.add(op, inputs)
            
            return resolved[name]

        return resolve(definition[const.KEY_OUTPUT])

    def evaluate(self, values: Mapping[str, bool]) -> bool:
        results: list[bool] = []

        def value(ref: NodeRef) -> bool:
            if isinstance(ref, ConstantRef):
                return ref.value
            
            if isinstance(ref, GateRef):
                return results[ref.index]
            
            return bool(values[ref.name])

        for gate in self.gates:
            if gate.op == const.OP_NOT:
                results.append(not value(gate.inputs[0]))
            
            elif gate.op == const.OP_AND:
                results.append(value(gate.inputs[0]) and value(gate.inputs[1]))
            
            else:
                results.append(value(gate.inputs[0]) or value(gate.inputs[1]))
        
        return value(self.output)
