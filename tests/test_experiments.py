"""Regression checks for experiment semantics and persistence."""

import csv
import io
import json
import subprocess
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

from recirc import Circuit, DFA
from recirc.analysis import AnalysisLimitExceeded, support_gate_frontier, capped_product
from recirc.case.analysis import analyze_policy, execute_sessions, timing_sessions
from recirc.case.dsl import CaseStudy, Policy, Requirement
from recirc.case.run import _csv, _compatible, load_results, main
from recirc.experiment_io import Checkpoint, atomic_json, compile_figure
from recirc.online import prepare_circuit_streaming
from recirc.synthetic.plotting import _scatter


def example():
    dfa = DFA("P", ("a", "b"), ("good", "dead"), "good", frozenset({"good"}), {"good": {"a": "good", "b": "dead"}, "dead": {"a": "dead", "b": "dead"}})
    study = CaseStudy("t", "Test", dfa.alphabet, (Requirement("P", dfa, "", "", ""),), (Policy("p", "P", "", ""),), lambda seed, count: [("kind", ("b",)), ("kind", ("a",))])
    return dfa, study


class ExperimentRegressions(unittest.TestCase):
    def test_session_boundaries_reset_permanent_violation(self):
        dfa, study = example()
        sessions = timing_sessions(study.workload(1, 2), 2)
        plan = prepare_circuit_streaming({"P": dfa}, Circuit("P", ("P",)))
        digests = execute_sessions(plan, sessions)
        self.assertEqual(digests[1], plan.execute(("a",), collect_behavior=False).digest)
        self.assertEqual(plan.execute(("b", "a")).released_symbols, 0)
        self.assertEqual(sum(plan.execute(t).released_symbols for t in sessions), 1)
        self.assertEqual(timing_sessions([("x", ("a", "b")), ("x", ("b",))], 1), (("a",),))

    def test_minimization_timeout_preserves_exact_product(self):
        _, study = example()
        with patch("recirc.case.reference.minimize_dfa", side_effect=AnalysisLimitExceeded("minimize-time", 1, 2, 0)):
            row = analyze_policy(study, study.policies[0], state_limit=100, time_limit=10, residual_h=0)
        self.assertEqual(row["status"], "limit:minimize")
        self.assertTrue(row["product_exact"])
        self.assertEqual(row["product_states"], 2)

    def test_csv_preserves_fields_from_later_policies(self):
        rows = list(csv.DictReader(io.StringIO(_csv([
            {"policy": "capped", "reach_states": 10},
            {"policy": "done", "minimal_states": 3, "minimum_support_exact": False},
        ]))))
        self.assertEqual(rows[1]["minimal_states"], "3")
        self.assertEqual(rows[1]["minimum_support_exact"], "False")
        self.assertEqual(rows[0]["reach_states"], "10")

    def test_quartile_bars_are_asymmetric_and_scaled(self):
        tex = _scatter([{"n": 1, "t_seconds_median": 4, "t_seconds_samples": [0, 2, 4, 5, 11], "t_seconds_iqr": 3}], "n", (("t_seconds_median", "time"),), "n", "time", log_x=False, log_y=False, y_scale=1000)
        self.assertIn("error bars", tex)
        self.assertIn("(1,4000) += (0,1000) -= (0,2000)", tex)
        tex = _scatter([{"n": 1, "t_seconds_median": 4, "t_seconds_iqr": 3}], "n", (("t_seconds_median", "time"),), "n", "time", log_x=False, log_y=False)
        self.assertNotIn("error bars", tex)

    def test_failed_pdf_cannot_leave_stale_success(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "plot.tex"
            path.write_text("invalid tex")
            path.with_suffix(".pdf").write_bytes(b"old pdf")
            with patch("recirc.experiment_io.shutil.which", return_value="pdflatex"), \
                 patch("recirc.experiment_io.subprocess.run", return_value=subprocess.CompletedProcess([], 1, "failure", "")):
                with self.assertRaises(RuntimeError):
                    compile_figure(path)
            self.assertFalse(path.with_suffix(".pdf").exists())
            self.assertIn("failure", path.with_suffix(".log").read_text())

    def test_checkpoint_resume_and_reject_incompatible_settings(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "checkpoint.json"
            checkpoint = Checkpoint(path, {"backend": "reference"}, False)
            checkpoint.save("p", {"answer": 42})
            resumed = Checkpoint(path, {"backend": "reference"}, True)
            self.assertEqual(resumed.get("p"), {"answer": 42})
            with self.assertRaises(ValueError):
                Checkpoint(path, {"backend": "vectorized"}, True)
            resumed.finish()
            self.assertTrue(json.loads(path.read_text())["complete"])

    def test_rebuild_refuses_incomplete_run(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            atomic_json(out / "results.json", {"metadata": {}})
            atomic_json(out / "normal-checkpoint.json", {"complete": False})
            with self.assertRaisesRegex(ValueError, "Unfinished"):
                load_results(out)

    def test_growth_settings_must_match_normal(self):
        one = dict(schema_version=1, settings=dict(study="ehr", backend="reference", state_limit=10))
        two = dict(one, settings=dict(one["settings"], state_limit=20))
        self.assertFalse(_compatible(one, two))

    def test_case_resume_skips_finished_policies(self):
        _, study = example()
        with tempfile.TemporaryDirectory() as temp, \
             patch("recirc.case.run.importlib.import_module") as module:
            module.return_value.build.return_value = study
            args = ["ehr", "--quick", "--output", temp, "--skip-sweep", "--skip-timing", "--no-pdf"]
            main(args)
            with patch("recirc.case.run.analyze_policy", side_effect=AssertionError("recomputed")):
                main(args + ["--resume"])
            self.assertTrue((Path(temp) / "ehr/results.json").exists())

    def test_one_case_command_includes_growth(self):
        _, study = example()
        study.growth = (("P", "P"),)
        with tempfile.TemporaryDirectory() as temp, \
             patch("recirc.case.run.importlib.import_module") as module:
            module.return_value.build.return_value = study
            main(["ehr", "--quick", "--output", temp, "--skip-timing", "--no-pdf"])
            out = Path(temp) / "ehr"
            self.assertTrue((out / "growth.json").exists())
            self.assertTrue((out / "growth.tex").exists())
            data, growth = load_results(out)
            self.assertEqual(len(growth), 1)
            self.assertEqual(len(data["policies"]), 1)

    def test_limited_frontier_is_not_certified(self):
        from recirc.analysis import SynthesisResult
        dfa, _ = example()
        product = capped_product({"P": dfa}, Circuit("P", ("P",)), 10).analysis
        with patch("recirc.analysis.synthesize_examples", return_value=SynthesisResult(None, 1, "time_limit", None, (), 0)):
            result = support_gate_frontier(product, 3, 10)
        self.assertFalse(result.complete)
        self.assertGreater(result.incomplete_searches, 0)
