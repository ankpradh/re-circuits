import itertools
import io
import unittest

from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from recirc import (
    Circuit,
    CircuitEnforcer,
    DFA,
    DirectEnforcer,
    ProductAnalysis,
    load_specification,
)

from recirc.cli import main
from recirc.circuit import GateRef


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "running-example.yaml"


class RunningExampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.spec = load_specification(EXAMPLE)

    def test_paper_trace(self) -> None:
        steps = CircuitEnforcer.from_dfas(self.spec.dfas, self.spec.circuits["target"]).run(self.spec.traces["paper"])
        
        self.assertEqual(
            [step.profile for step in steps],
            [
                (False, False, False),
                (True, False, True),
                (False, False, False),
                (False, True, True),
                (True, True, False),
                (False, True, True),
                (True, True, False),
                (False, True, True),
            ],
        )
        
        self.assertEqual(
            [step.component_releases for step in steps],
            [
                ((), (), ()),
                (("b", "a"), (), ("b", "a")),
                ((), (), ()),
                ((), ("b", "a", "b", "b"), ("b", "b")),
                (("b", "b", "a"), ("a",), ()),
                ((), ("b",), ("a", "b")),
                (("b", "a"), ("a",), ()),
                ((), ("b",), ("a", "b")),
            ],
        )
        
        self.assertEqual(
            [step.release for step in steps],
            [(), ("b", "a"), (), ("b", "b"), (), ("a", "b"), (), ("a", "b")],
        )
        
        self.assertEqual(steps[-1].output, self.spec.traces["paper"])

    def test_other_circuits_on_same_trace(self) -> None:
        expected = {
            "conjunction": [(), (), (), (), tuple("babba"), (), tuple("ba"), ()],
            "disjunction": [
                (),
                tuple("ba"),
                (),
                tuple("bb"),
                ("a",),
                ("b",),
                ("a",),
                ("b",),
            ],
            "complement_q": [("b",), ("a",), ("b",), (), (), (), (), ()],
            "always": [(event,) for event in self.spec.traces["paper"]],
            "never": [()] * len(self.spec.traces["paper"]),
        }
        
        for name, blocks in expected.items():
            with self.subTest(circuit=name):
                actual = CircuitEnforcer.from_dfas(self.spec.dfas, self.spec.circuits[name]).run(self.spec.traces["paper"])
                self.assertEqual([step.release for step in actual], blocks)

    def test_every_named_circuit_matches_direct_enforcer(self) -> None:
        for name, circuit in self.spec.circuits.items():
            for length in range(8):
                for word in itertools.product(self.spec.alphabet, repeat=length):
                    with self.subTest(circuit=name, word="".join(word)):
                        online = CircuitEnforcer.from_dfas(self.spec.dfas, circuit)
                        direct = DirectEnforcer(self.spec.dfas, circuit)
                        self.assertEqual(tuple(step.release for step in online.run(word)), direct.run(word))

    def test_releases_match_longest_accepted_prefix_definition(self) -> None:
        for name, circuit in self.spec.circuits.items():
            for length in range(7):
                for word in itertools.product(self.spec.alphabet, repeat=length):
                    actual = CircuitEnforcer.from_dfas(self.spec.dfas, circuit).run(word)
                    previous_output = ()
                    expected = []
                    for i in range(1, len(word) + 1):
                        prefix = word[:i]
                        values = {
                            component: dfa.accepts(prefix)
                            for component, dfa in self.spec.dfas.items()
                        }
                        
                        if circuit.evaluate(values):
                            expected.append(prefix[len(previous_output) :])
                            previous_output = prefix
                        else:
                            expected.append(())
                    
                    with self.subTest(circuit=name, word="".join(word)):
                        self.assertEqual(tuple(step.release for step in actual), tuple(expected))

    def test_product_analysis(self) -> None:
        target = ProductAnalysis.build(self.spec.dfas, self.spec.circuits["target"])
        self.assertEqual(target.buffer_bound(), 1)
        self.assertEqual(target.memory_growth(), ("bounded", None))
        self.assertEqual(set(target.minimum_support()), {"P", "Q", "R"})
        
        equal, witness = target.equivalent(self.spec.circuits["p_or_r"])
        self.assertFalse(equal)
        self.assertTrue(witness)
        self.assertNotEqual(
            DirectEnforcer(self.spec.dfas, self.spec.circuits["target"]).run(witness),
            DirectEnforcer(self.spec.dfas, self.spec.circuits["p_or_r"]).run(witness),
        )
        
        equal, witness = target.equivalent(Circuit("R | (P & ~Q)", self.spec.dfas))
        self.assertTrue(equal)
        self.assertIsNone(witness)

    def test_distinct_buffer_and_memory_boundedness(self) -> None:
        complement = ProductAnalysis.build(self.spec.dfas, self.spec.circuits["complement_q"])
        self.assertIsNone(complement.buffer_bound())
        self.assertEqual(complement.memory_growth(), ("bounded", None))
        self.assertEqual(complement.minimum_support(), ("Q",))
        self.assertEqual(ProductAnalysis.build(self.spec.dfas, self.spec.circuits["always"]).buffer_bound(), 0)
        self.assertEqual(ProductAnalysis.build(self.spec.dfas, self.spec.circuits["never"]).memory_growth(), ("bounded", None))

    def test_rejects_unsafe_circuit_syntax(self) -> None:
        for expression in ["__import__('os')", "P and Q", "P ^ Q", "P.attr"]:
            with self.subTest(expression=expression):
                with self.assertRaises(ValueError):
                    Circuit(expression, self.spec.dfas)

    def test_explicit_dag_matches_paper_circuit(self) -> None:
        expression = self.spec.circuits["target"]
        dag = self.spec.circuits["target_dag"]
        self.assertEqual((dag.gate_count, dag.depth), (3, 3))
        self.assertEqual(dag.observed_components, {"P", "Q", "R"})
        
        for bits in itertools.product((False, True), repeat=3):
            values = dict(zip(("P", "Q", "R"), bits))
            self.assertEqual(expression.evaluate(values), dag.evaluate(values))
        
        result = ProductAnalysis.build(self.spec.dfas, expression)
        self.assertEqual(result.equivalent(dag), (True, None))

    def test_named_gate_is_shared(self) -> None:
        expression = self.spec.circuits["shared_expression"]
        dag = self.spec.circuits["shared_dag"]
        self.assertEqual((expression.gate_count, dag.gate_count), (5, 5))
        self.assertEqual((expression.depth, dag.depth), (3, 3))
        fanouts = [
            sum(ref == GateRef(i) for gate in dag.gates for ref in gate.inputs)
            for i in range(dag.gate_count)
        ]
        
        self.assertIn(2, fanouts)
        for bits in itertools.product((False, True), repeat=3):
            values = dict(zip(("P", "Q", "R"), bits))
            self.assertEqual(expression.evaluate(values), dag.evaluate(values))

    def test_dag_rejects_cycles_and_bad_gates(self) -> None:
        invalid = [
            {"gates": {"loop": {"op": "not", "inputs": ["loop"]}}, "output": "loop"},
            {"gates": {"g": {"op": "or", "inputs": ["P", "missing"]}}, "output": "g"},
            {"gates": {"P": {"op": "not", "inputs": ["Q"]}}, "output": "P"},
            {"gates": {"g": {"op": "and", "inputs": ["P"]}}, "output": "g"},
            {"gates": {"g": {"op": "xor", "inputs": ["P", "Q"]}}, "output": "g"},
        ]
        
        for definition in invalid:
            with self.subTest(definition=definition):
                with self.assertRaises(ValueError):
                    Circuit(definition, self.spec.dfas)

    def test_unused_and_identical_dag_gates(self) -> None:
        definition = {
            "gates": {
                "result": {"op": "or", "inputs": ["first", "second"]},
                "second": {"op": "and", "inputs": ["P", "Q"]},
                "unused": {"op": "not", "inputs": ["R"]},
                "first": {"op": "and", "inputs": ["P", "Q"]},
            },
            "output": "result",
        }
        
        circuit = Circuit(definition, self.spec.dfas)
        self.assertEqual(circuit.gate_count, 2)
        self.assertEqual(circuit.observed_components, {"P", "Q"})
        self.assertTrue(circuit.evaluate({"P": True, "Q": True}))

    def test_constant_and_gate_references_are_distinct(self) -> None:
        circuit = Circuit("(~True) | (~(~P))", self.spec.dfas)
        self.assertEqual(circuit.gate_count, 4)
        self.assertFalse(circuit.evaluate({"P": False}))
        self.assertTrue(circuit.evaluate({"P": True}))

    def test_dag_constants_and_direct_outputs(self) -> None:
        direct = Circuit({"gates": {}, "output": "P"}, self.spec.dfas)
        self.assertEqual((direct.gate_count, direct.depth), (0, 0))
        self.assertEqual(direct.observed_components, {"P"})
        
        constant = Circuit({"gates": {}, "output": True}, self.spec.dfas)
        self.assertEqual(constant.gate_count, 0)
        self.assertTrue(constant.evaluate({}))
        
        with_gate = Circuit(
            {
                "gates": {"result": {"op": "or", "inputs": ["P", True]}},
                "output": "result",
            },
            self.spec.dfas,
        )
        
        self.assertTrue(with_gate.evaluate({"P": False}))

    def test_omitted_transitions_are_self_loops(self) -> None:
        self.assertEqual(self.spec.dfas["P"].transitions["p0"]["b"], "p0")
        self.assertEqual(self.spec.dfas["P"].transitions["p1"]["a"], "p1")
        self.assertEqual(self.spec.dfas["Q"].transitions["q2"], {"a": "q2", "b": "q2"})

    def test_named_traces_start_fresh_executions(self) -> None:
        for name, trace in self.spec.traces.items():
            with self.subTest(trace=name):
                online = CircuitEnforcer.from_dfas(self.spec.dfas, self.spec.circuits["target"])
                direct = DirectEnforcer(self.spec.dfas, self.spec.circuits["target"])
                self.assertEqual(tuple(step.release for step in online.run(trace)), direct.run(trace))

    def test_cli_runs_named_and_all_traces(self) -> None:
        def output(*arguments: str) -> str:
            buffer = io.StringIO()
            with patch("sys.argv", ["recirc", "run", str(EXAMPLE), "target", *arguments]):
                with redirect_stdout(buffer):
                    main()
            return buffer.getvalue()

        selected = output("--trace", "after_bb")
        self.assertIn("Trace: after_bb", selected)
        self.assertNotIn("Trace: paper", selected)
        all_traces = output("--all-traces")
        
        for name in self.spec.traces:
            self.assertEqual(all_traces.count(f"Trace: {name}\n"), 1)
        self.assertEqual(all_traces.count("Round event prefix"), len(self.spec.traces))

    def test_cli_rejects_specification_first_syntax(self) -> None:
        for command in ("run", "analyze"):
            with self.subTest(command=command):
                with redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as error:
                        main([str(EXAMPLE), command, "target"])
                self.assertEqual(error.exception.code, 2)


class GraphAnalysisTests(unittest.TestCase):
    def analyze(
        self,
        alphabet: tuple[str, ...],
        states: tuple[str, ...],
        initial: str,
        accepting: frozenset[str],
        transitions: dict[str, dict[str, str]],
    ) -> ProductAnalysis:
        dfa = DFA("A", alphabet, states, initial, accepting, transitions)
        return ProductAnalysis.build({"A": dfa}, Circuit("A", ["A"]))

    def test_rejecting_initial_state_does_not_count_as_pending(self) -> None:
        analysis = self.analyze(
            ("a",),
            ("q0", "q1"),
            "q0",
            frozenset({"q1"}),
            {"q0": {"a": "q1"}},
        )
        
        self.assertEqual(analysis.buffer_bound(), 0)

    def test_logarithmic_and_linear_growth(self) -> None:
        counting = self.analyze(
            ("a", "#"),
            ("q0", "qf", "dead"),
            "q0",
            frozenset({"qf"}),
            {"q0": {"#": "qf"}, "qf": {"a": "dead", "#": "dead"}},
        )
        
        self.assertIsNone(counting.buffer_bound())
        self.assertEqual(counting.memory_growth(), ("logarithmic", 1))

        binary = self.analyze(
            ("0", "1", "#"),
            ("q0", "qf", "dead"),
            "q0",
            frozenset({"qf"}),
            {"q0": {"#": "qf"}, "qf": {"0": "dead", "1": "dead", "#": "dead"}},
        )
        
        self.assertEqual(binary.memory_growth(), ("linear", None))

    def test_two_simple_cycles_have_degree_two(self) -> None:
        analysis = self.analyze(
            ("a", "b", "#"),
            ("q0", "q1", "qf", "dead"),
            "q0",
            frozenset({"qf"}),
            {
                "q0": {"b": "q1", "#": "qf"},
                "q1": {"a": "dead", "#": "qf"},
                "qf": {"a": "dead", "b": "dead", "#": "dead"},
            },
        )
        
        self.assertEqual(analysis.memory_growth(), ("logarithmic", 2))

    def test_multi_character_alphabet_symbols(self) -> None:
        dfa = DFA(
            "A",
            ("login", "request"),
            ("idle", "active"),
            "idle",
            frozenset({"active"}),
            {"idle": {"login": "active"}, "active": {"request": "idle"}},
        )
        
        circuit = Circuit("A", ["A"])
        steps = CircuitEnforcer.from_dfas({"A": dfa}, circuit).run(("request", "login", "login", "request"))
        
        self.assertEqual(tuple(step.release for step in steps), ((), ("request", "login"), ("login",), ()))


if __name__ == "__main__":
    unittest.main()
