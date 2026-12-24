import unittest
import random

from collections import deque
from itertools import product

from recirc import Circuit, DFA
from recirc.enforcement import CircuitEnforcer
from recirc.product import ProductAnalysis
from recirc.analysis import *
from recirc.synthetic.generators import *
from recirc.measurement import measure
from recirc.synthetic.execution import online_measurements
from recirc.online import prepare_combiner_streaming, prepare_component_streaming, run_monolithic_streaming, run_streaming
from recirc.synthetic.policies import _independent_run, _shared_run
from recirc.synthetic.run import digest_blocks


class StudyAlgorithmTests(unittest.TestCase):
    def setUp(self) -> None:
        sigma = ("a", "b")
        self.p = DFA(
            "P", sigma, ("p0", "p1"), "p0", frozenset({"p1"}),
            {"p0": {"a": "p1", "b": "p0"}, "p1": {"a": "p1", "b": "p0"}},
        )
        self.q = DFA(
            "Q", sigma, ("q0", "q1"), "q0", frozenset({"q1"}),
            {"q0": {"a": "q0", "b": "q1"}, "q1": {"a": "q1", "b": "q1"}},
        )
        self.bank = {"P": self.p, "Q": self.q}

    def test_product_target_and_minimization(self) -> None:
        circuit = Circuit("P & Q", self.bank)
        product = capped_product(self.bank, circuit, 10).analysis
        target = target_dfa(product)
        count, classes = minimize_dfa(target)
        self.assertEqual(count, 3)
        self.assertEqual(set(classes), set(target.states))

    def test_product_limit_is_explicit(self) -> None:
        with self.assertRaises(AnalysisLimitExceeded) as raised:
            capped_product(self.bank, Circuit("P | Q", self.bank), 1)
        self.assertEqual(raised.exception.reason, "state")
        self.assertEqual(raised.exception.explored_states, 1)
        self.assertGreater(raised.exception.explored_transitions, 0)

    def test_branch_and_bound_support_matches_exhaustive(self) -> None:
        circuit = Circuit("P | Q", self.bank)
        product = capped_product(self.bank, circuit, 10).analysis
        support, _ = minimum_support(product)
        self.assertEqual(set(support), set(product.minimum_support()))

    def test_exact_gate_search(self) -> None:
        circuit = Circuit("P & Q", self.bank)
        product = capped_product(self.bank, circuit, 10).analysis
        result = exact_gate_count(product, max_gates=2, state_limit=1000)
        self.assertEqual(result.status, "complete")
        self.assertEqual(result.gates, 1)
        self.assertTrue(product.equivalent(Circuit(result.expression, self.bank))[0])
        cegis = cegis_synthesis(product, max_gates=2, state_limit=1000)
        self.assertEqual(cegis.synthesis.gates, result.gates)
        self.assertTrue(product.equivalent(Circuit(cegis.synthesis.expression, self.bank))[0])

    def test_full_cube_baseline_and_reached_profile_frontier(self) -> None:
        bank = correlated_bank(4, 8, 2, 45)
        circuit = Circuit(correlated_expression(4), bank)
        reached = capped_product(bank, circuit, 100).analysis
        reached_result = exact_gate_count(reached, 5, 100000)
        ordinary_result = ordinary_gate_count(circuit, 5, 100000)
        self.assertEqual(reached_result.status, "complete")
        self.assertEqual(ordinary_result.status, "complete")
        self.assertLess(reached_result.gates, ordinary_result.gates)
        frontier = support_gate_frontier(reached, 5, 100000)
        self.assertTrue(frontier)
        self.assertTrue(all(
            not (
                other.observations <= point.observations
                and other.gates <= point.gates
                and (other.observations < point.observations or other.gates < point.gates)
            )
            for point in frontier for other in frontier if other != point
        ))

    def test_residual_curve_is_monotone(self) -> None:
        rows = residual_counts(self.p, 5)
        counts = [row["residual_states"] for row in rows]
        self.assertEqual(counts, sorted(counts))

    def test_residual_counts_match_finite_block_transducer(self) -> None:
        dfa = memory_case("bounded_path", 3, 12, 7).dfas["A0"]
        initial = (dfa.initial, ())
        queue = deque([initial])
        transitions = {}
        while queue:
            state, pending = queue.popleft()
            if (state, pending) in transitions:
                continue
            row = {}
            for symbol in dfa.alphabet:
                next_state = dfa.step(state, symbol)
                extended = pending + (symbol,)
                release = extended if next_state in dfa.accepting else ()
                successor = (next_state, () if release else extended)
                row[symbol] = (release, successor)
                if successor not in transitions:
                    queue.append(successor)
            transitions[(state, pending)] = row
            self.assertLessEqual(len(transitions), 100)
        classes = {state: 0 for state in transitions}
        while True:
            signatures = {
                state: tuple(
                    (transitions[state][symbol][0], classes[transitions[state][symbol][1]])
                    for symbol in dfa.alphabet
                )
                for state in transitions
            }
            identifiers = {signature: i for i, signature in enumerate(set(signatures.values()))}
            refined = {state: identifiers[signature] for state, signature in signatures.items()}
            if all((classes[left] == classes[right]) == (refined[left] == refined[right])
                   for left in classes for right in classes):
                classes = refined
                break
            classes = refined
        expected = [
            len({classes[state] for state in transitions if len(state[1]) <= h})
            for h in range(5)
        ]
        actual = [row["residual_states"] for row in residual_counts(dfa, 4)]
        self.assertEqual(actual, expected)

    def test_epsilon_acceptance_without_future_release_has_one_residual(self) -> None:
        dfa = DFA(
            "E", ("a",), ("start", "dead"), "start", frozenset({"start"}),
            {"start": {"a": "dead"}, "dead": {"a": "dead"}},
        )
        self.assertEqual(
            [row["residual_states"] for row in residual_counts(dfa, 4)],
            [1, 1, 1, 1, 1],
        )

    def test_default_suite_contains_requested_stress_limits(self) -> None:
        cases = default_cases()
        self.assertEqual(max(len(next(iter(case.dfas.values())).alphabet) for case in cases), 16)
        self.assertEqual(max(max(len(dfa.states) for dfa in case.dfas.values()) for case in cases), 100)
        self.assertEqual(max(len(case.trace) for case in cases), 4096)
        self.assertEqual(
            {case.parameters.get("accepting_density") for case in cases if case.family == "random"},
            {0.2, 0.5, 0.8},
        )
        self.assertEqual(
            {case.parameters.get("accessible") for case in cases if case.family == "random"},
            {False, True},
        )
        self.assertTrue({"bank_shape", "product_density", "circuit_shape"} <= {
            case.family for case in cases
        })
        for case in cases:
            validation = validate_case(case)
            self.assertTrue(validation["common_alphabet"])
            self.assertTrue(validation["complete_transition_tables"])

    def test_streaming_modes_match_reference_blocks(self) -> None:
        circuit = Circuit("P | ~Q", self.bank)
        trace = tuple("abbaab")
        reference = CircuitEnforcer.from_dfas(self.bank, circuit).run(trace)
        expected = digest_blocks([step.release for step in reference])
        for observed_only in (False, True):
            self.assertEqual(
                run_streaming(self.bank, circuit, trace, observed_only).digest,
                expected,
            )
        constant = Circuit("False", self.bank)
        expected_empty = digest_blocks([() for _ in trace])
        self.assertEqual(
            run_streaming(self.bank, constant, trace, observed_only=True).digest,
            expected_empty,
        )
        product_analysis = capped_product(self.bank, circuit, 10).analysis
        monolithic = target_dfa(product_analysis)
        self.assertEqual(
            run_monolithic_streaming(monolithic, trace).digest,
            expected,
        )

    def test_parallel_estimate_uses_independent_components(self) -> None:
        circuit = Circuit("P | ~Q", self.bank)
        trace = tuple("abbaab")
        case = type("Case", (), {
            "case_id": "parallel-test",
            "dfas": self.bank,
            "circuit": circuit,
            "trace": trace,
        })()
        component = prepare_component_streaming(self.p).execute(trace)
        self.assertEqual(component.release_rounds, 3)
        self.assertEqual(component.released_symbols, 5)
        expected = digest_blocks([
            step.release
            for step in CircuitEnforcer.from_dfas(self.bank, circuit).run(trace)
        ])
        self.assertEqual(
            prepare_combiner_streaming(self.bank, circuit, trace).execute(trace).digest,
            expected,
        )
        result = online_measurements(case, 1, 0.0001, None)
        self.assertEqual(result["ideal_parallel_observed_component_count"], 2)
        self.assertGreaterEqual(
            result["ideal_parallel_observed_component_seconds_max"],
            result["ideal_parallel_observed_component_seconds_mean"],
        )
        self.assertLessEqual(
            result["ideal_parallel_observed_critical_path_speedup"],
            result["ideal_parallel_observed_balanced_speedup"],
        )
        self.assertEqual(len(result["parallel_component_measurements"]), 2)

    def test_policy_reuse_digest_includes_every_round(self) -> None:
        circuit = Circuit("P | Q", self.bank)
        trace = tuple("abbaab")
        reference = CircuitEnforcer.from_dfas(self.bank, circuit).run(trace)
        expected = digest_blocks([step.release for step in reference])
        self.assertEqual(_shared_run(self.bank, (circuit,), trace, False), (expected,))
        self.assertEqual(_shared_run(self.bank, (circuit,), trace, True), (expected,))
        self.assertEqual(_independent_run(self.bank, (circuit,), trace), (expected,))

    def test_measurement_retains_samples_and_calibrates_short_calls(self) -> None:
        result = measure(
            lambda: 2 + 2, repeats=3, minimum_sample_seconds=0.0001,
            maximum_batch_size=4096,
        )
        self.assertEqual(result.value, 4)
        self.assertGreaterEqual(len(result.wall_samples), 3)
        self.assertEqual(len(result.cpu_samples), len(result.wall_samples))
        self.assertGreater(result.batch_size, 1)

    def test_seeded_random_differential_semantics(self) -> None:
        rng = random.Random(9191)
        for _ in range(50):
            count = rng.randint(1, 4)
            bank = random_bank(
                count, rng.randint(1, 4), rng.randint(1, 3),
                rng.choice((0.2, 0.5, 0.8)), rng.randrange(100000),
                accessible=rng.choice((True, False)),
            )
            circuit = Circuit(
                random_expression(tuple(bank), rng.randint(0, 7), rng.randrange(100000)),
                bank,
            )
            explicit = capped_product(bank, circuit, 10000).analysis
            reference = ProductAnalysis.build(bank, circuit)
            self.assertEqual(explicit.transitions, reference.transitions)
            self.assertEqual(explicit.profiles, reference.profiles)
            self.assertEqual(set(explicit.profile_witnesses), set(reference.profile_witnesses))
            self.assertEqual(
                len(minimum_support(explicit)[0]), len(explicit.minimum_support())
            )
            trace = tuple(rng.choice(explicit.alphabet) for _ in range(30))
            release_steps = CircuitEnforcer.from_dfas(bank, circuit).run(trace)
            expected = digest_blocks([step.release for step in release_steps])
            self.assertEqual(run_streaming(bank, circuit, trace, False).digest, expected)
            self.assertEqual(run_streaming(bank, circuit, trace, True).digest, expected)

    def test_succinct_component_automata_recognize_their_patterns(self) -> None:
        case = succinct_case(4, 16, 9)
        width = case.parameters["code_width"]
        for index, dfa in enumerate(case.dfas.values()):
            pattern = ("#",) + tuple(f"{index:0{width}b}")
            for length in range(6):
                for word in product(dfa.alphabet, repeat=length):
                    expected = any(
                        word[offset : offset + len(pattern)] == pattern
                        for offset in range(len(word) - len(pattern) + 1)
                    )
                    self.assertEqual(dfa.accepts(word), expected)


if __name__ == "__main__":
    unittest.main()
