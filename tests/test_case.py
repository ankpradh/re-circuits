"""Cross-check the vectorized and reference implementations."""

import random
import unittest

from unittest.mock import patch

try:
    import numpy as np
    import scipy
except ImportError:
    raise unittest.SkipTest("vectorized tests require the experiments extra")

from recirc.circuit import Circuit
from recirc.analysis import capped_product, minimize_dfa, minimum_support, target_dfa
from recirc import vectorized as engine
from recirc.case.analysis import memory_profile, replay
from recirc.case.analysis import analyze_policy, residual_bits
from recirc.analysis import residual_counts
from recirc.enforcement import CircuitEnforcer
from recirc.online import prepare_circuit_streaming, prepare_component_streaming
from recirc.case.dsl import CaseStudy, Policy, Requirement, window
from recirc.synthetic.generators import random_dfa, random_expression


def _bank(seed: int):
    rng = random.Random(seed)
    sigma = ("a", "b", "c")[: rng.randint(2, 3)]
    count = rng.randint(2, 4)
    dfas = {f"C{i}": random_dfa(f"C{i}", sigma, rng.randint(2, 6), 0.4, seed * 31 + i) for i in range(count)}
    expression = random_expression(tuple(dfas), rng.randint(1, 2 * count), seed)
    return dfas, Circuit(expression, tuple(dfas))


class EngineAgreement(unittest.TestCase):
    def test_fresh_vectorized_states_share_tables_and_reset_independently(self):
        from test_experiments import example
        dfa, _ = example()
        states = engine.VectorizedStates({"P": dfa})
        states.step("b")
        first, second = states.fresh(), states.fresh()
        self.assertIs(first.table, states.table)
        self.assertIs(first.accepting, states.accepting)
        self.assertFalse(first.table.flags.writeable)
        self.assertFalse(first.accepting.flags.writeable)
        self.assertFalse(first.initial.flags.writeable)
        self.assertFalse(np.shares_memory(first.states, second.states))
        self.assertEqual(first.step("b"), (False,))
        self.assertEqual(second.step("a"), (True,))
        self.assertEqual(states.step("a"), (False,))
        self.assertEqual(first.fresh().step("a"), (True,))
        self.assertEqual(engine.VectorizedStates({}).fresh().step("a"), ())

    def test_streaming_plans_reuse_tables_and_reset_each_execution(self):
        from test_experiments import example
        dfa, _ = example()
        banks = [({"P": dfa}, Circuit(expression, ("P",))) for expression in ("P", "True", "False")] + [_bank(seed) for seed in range(6)]
        for dfas, circuit in banks:
            traces = ((), tuple(dfas[next(iter(dfas))].alphabet) * 3, ("b",), ("a",))
            for observed_only in (False, True):
                for black_box in (False, True):
                    reference = prepare_circuit_streaming(dfas, circuit, observed_only=observed_only, black_box_components=black_box)
                    vectorized = prepare_circuit_streaming(dfas, circuit, observed_only=observed_only, black_box_components=black_box, backend="vectorized")
                    with patch.object(engine.VectorizedStates, "__init__", side_effect=AssertionError("tables rebuilt during execution")):
                        for trace in traces * 2:
                            slow, fast = reference.execute(trace), vectorized.execute(trace)
                            for key in ("digest", "released_symbols", "unreleased_symbols", "release_rounds", "maximum_pending"):
                                self.assertEqual(getattr(slow, key), getattr(fast, key), (circuit.expression, trace, key))
            for dfa in dfas.values():
                reference = prepare_component_streaming(dfa)
                vectorized = prepare_component_streaming(dfa, backend="vectorized")
                with patch.object(engine.VectorizedStates, "__init__", side_effect=AssertionError("tables rebuilt during execution")):
                    for trace in traces * 2:
                        self.assertEqual(reference.execute(trace), vectorized.execute(trace))

    def test_collisions_fail_instead_of_discarding_states(self):
        from test_experiments import example
        dfa, _ = example()
        with patch.object(engine, "_radix", return_value=None), \
             patch.object(engine, "_keys", side_effect=lambda digits, radix, mult: np.zeros(len(digits), dtype=np.uint64)):
            with self.assertRaisesRegex(AssertionError, "collision"):
                engine.explore(engine.Bank.compile({"P": dfa}), 100, 10)

    def test_backends_agree_on_products_enforcement_and_case_analysis(self):
        for seed in range(12):
            dfas, circuit = _bank(seed)
            reference = capped_product(dfas, circuit, 10000).analysis
            fast = capped_product(dfas, circuit, 10000, backend="vectorized").analysis
            self.assertEqual(fast.transitions, reference.transitions)
            self.assertEqual(fast.profiles, reference.profiles)
            self.assertEqual(set(fast.profile_witnesses), set(reference.profile_witnesses))
            trace = tuple(random.Random(seed + i).choice(reference.alphabet) for i in range(30))
            slow_steps = CircuitEnforcer.from_dfas(dfas, circuit).run(trace)
            fast_steps = CircuitEnforcer.from_dfas(dfas, circuit, backend="vectorized").run(trace)
            self.assertEqual(slow_steps, fast_steps)
            slow_digest = prepare_circuit_streaming(dfas, circuit).execute(trace).digest
            fast_digest = prepare_circuit_streaming(dfas, circuit, backend="vectorized").execute(trace).digest
            self.assertEqual(slow_digest, fast_digest)

        from test_experiments import example
        _, study = example()
        rows = [analyze_policy(study, study.policies[0], state_limit=100, time_limit=10, residual_h=2, backend=b) for b in ("reference", "vectorized")]

        for key in ("product_states", "minimal_states", "target_bits", "target_regime", "minimum_support"):
            self.assertEqual(rows[0][key], rows[1][key], key)

    def test_product_minimization_support(self) -> None:
        for seed in range(60):
            dfas, circuit = _bank(seed)
            reference = capped_product(dfas, circuit, 10**6).analysis
            minimal, _ = minimize_dfa(target_dfa(reference))
            support, _ = minimum_support(reference)
            product = engine.explore(engine.Bank.compile(dfas), 10**6, 60)
            accept = engine.circuit_labels(product, circuit)
            classes, count = engine.minimize(product.succ, accept, 60)
            vectors = engine.reachable_vectors(product)
            names = tuple(dfas)
            labels = np.array([circuit.evaluate({n: bool((int(v) >> i) & 1) for i, n in enumerate(names)}) for v in vectors])
            found, exact = engine.minimum_support(vectors, labels, list(range(len(names))))
            self.assertEqual(len(product.digits), len(reference.transitions), seed)
            self.assertEqual(count, minimal, seed)
            self.assertEqual(
                sorted(vectors.tolist()),
                sorted(sum(int(b) << i for i, b in enumerate(p))
                       for p in reference.profile_witnesses), seed)
            self.assertTrue(exact)
            self.assertEqual(len(found), len(support), seed)
            table, final, _ = engine.minimal_table(product, accept, classes, count)
            quotient = engine.quotient(product, accept, classes, count, "q")
            fast = engine.pending_memory(table, final)
            slow = memory_profile(quotient)
            for key in ("buffer_bound", "live_bound", "regime", "degree"):
                self.assertEqual(fast[key], slow[key], (seed, key))

    def test_hashed_keys(self) -> None:
        # Exceed the mixed-radix key range to test hashed keys.
        sigma = ("tick", "x", "y")
        dfas = {f"W{i}": window(f"W{i}", sigma, {"x"} if i % 2 else {"y"}, 3 + i % 3, 2 + i % 2) for i in range(15)}
        circuit = Circuit(" & ".join(dfas), tuple(dfas))
        bank = engine.Bank.compile(dfas)
        bits = sum(int(np.ceil(np.log2(max(len(t), 2)))) for t in bank.tables)
        self.assertGreater(bits, 62)
        product = engine.explore(bank, 10**6, 60)
        reference = capped_product(dfas, circuit, 10**6).analysis
        self.assertEqual(len(product.digits), len(reference.transitions))


class ReplayAgreement(unittest.TestCase):
    def test_black_box_matches_monolith(self) -> None:
        dfas, circuit = _bank(7)
        study = CaseStudy(
            "t", "t", next(iter(dfas.values())).alphabet,
            tuple(Requirement(n, d, "", "", "") for n, d in dfas.items()),
            (Policy("p", circuit.expression, "", ""),),
            lambda seed, count: [],
        )
        product = engine.explore(engine.Bank.compile(dfas), 10**6, 60)
        accept = engine.circuit_labels(product, circuit)
        classes, count = engine.minimize(product.succ, accept, 60)
        table, final, initial = engine.minimal_table(product, accept, classes, count)
        monolith = engine.Monolith(table, final, initial, study.sigma)
        rng = random.Random(3)
        traces = [("k", tuple(rng.choice(study.sigma) for _ in range(40))) for _ in range(50)]
        result = replay(study, study.policies[0], monolith, traces)
        self.assertEqual(result["mismatches"], 0)


if __name__ == "__main__":
    unittest.main()
