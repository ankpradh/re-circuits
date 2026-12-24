"""Generate, execute, validate, and report the reproducible experiment suite."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time

from pathlib import Path
from typing import Callable, Mapping

import yaml

from recirc.circuit import Circuit
from recirc.product import ProductAnalysis
from recirc.specification import load_specification
from recirc.analysis import *
from recirc.synthetic.execution import digest_blocks, online_measurements
from recirc.synthetic.generators import BENCHMARK_SCHEMA_VERSION, GENERATOR_VERSION, BenchmarkCase, case_document, default_cases, write_cases
from recirc.measurement import Measurement, measure
from recirc.synthetic.plotting import generate_plots
from recirc.synthetic.policies import policy_reuse_experiments
from recirc.experiment_io import Checkpoint, atomic_json, atomic_text, provenance


PACKAGE = Path(__file__).resolve().parents[1]
CONFIGS = Path(__file__).resolve().parent / "configs"
RESULT_SCHEMA_VERSION = 4


def _measurement(function: Callable[[], object], config: Mapping[str, object]) -> Measurement[object]:
    return measure(function, repeats=int(config["measurement_repeats"]), minimum_sample_seconds=float(config["minimum_sample_seconds"]))


def _synthesis_fields(prefix: str, result: object) -> dict[str, object]:
    return {
        f"{prefix}_minimum_gate_count": result.gates,
        f"{prefix}_expression": result.expression,
        f"{prefix}_synthesis_status": result.status,
        f"{prefix}_synthesis_search_states": result.explored_states,
        f"{prefix}_synthesis_states_by_gate": list(result.states_by_gate),
        f"{prefix}_synthesis_generated_candidates": result.generated_candidates,
    }


def _analyze_component_minimization(case: BenchmarkCase, original_minimal_states: int, config: Mapping[str, object]) -> dict[str, object]:
    minimized_bank = {name: quotient_dfa(dfa, name, backend=str(config.get("backend", "reference"))) for name, dfa in case.dfas.items()}
    minimized_entries = sum(len(dfa.states) * len(dfa.alphabet) for dfa in minimized_bank.values())
    measurement = _measurement(
        lambda: capped_product(
            minimized_bank, case.circuit, int(config["product_state_limit"]), float(config["product_time_limit_seconds"]),
            backend=str(config.get("backend", "reference")),
        ),
        config,
    )
    product = measurement.value.analysis
    minimized_target_states, _ = minimize_dfa(target_dfa(product), backend=str(config.get("backend", "reference")))
    if minimized_target_states != original_minimal_states:
        raise AssertionError(f"component minimization changed {case.case_id}")

    output = {
        "component_minimization_status": "complete",
        "minimized_component_states": sum(len(dfa.states) for dfa in minimized_bank.values()),
        "minimized_component_transition_entries": minimized_entries,
        "minimized_component_reachable_product_states": len(product.transitions),
    }
    output.update(measurement.fields("component_minimized_product"))

    return output


def analyze_case(case: BenchmarkCase, config: Mapping[str, object], *, specification_bytes: int, parse_seconds: float, validation: Mapping[str, object]) -> dict[str, object]:
    circuit = case.circuit
    sigma = next(iter(case.dfas.values())).alphabet
    component_states = sum(len(dfa.states) for dfa in case.dfas.values())
    transition_entries = sum(len(dfa.states) * len(dfa.alphabet) for dfa in case.dfas.values())
    cartesian = 1

    for dfa in case.dfas.values():
        cartesian *= len(dfa.states)

    record: dict[str, object] = {
        "result_schema_version": RESULT_SCHEMA_VERSION,
        "case_id": case.case_id,
        "backend": config.get("backend", "reference"),
        "bank_id": case.bank_id or case.case_id,
        "family": case.family,
        "tier": case.tier,
        "seed": case.seed,
        "circuit_kind": case.circuit_kind,
        "trace_kind": case.trace_kind,
        "component_count": len(case.dfas),
        "component_states": component_states,
        "maximum_component_states": max(len(dfa.states) for dfa in case.dfas.values()),
        "alphabet_size": len(sigma),
        "component_transition_entries": transition_entries,
        "cartesian_product_states": cartesian,
        "circuit_gates": circuit.gate_count,
        "circuit_depth": circuit.depth,
        "circuit_observations": len(circuit.observed_components),
        "trace_length": len(case.trace),
        "specification_bytes": specification_bytes,
        "yaml_parse_seconds": parse_seconds,
        "parameters": dict(case.parameters),
        "validation": dict(validation),
        "analysis_status": "not_requested" if case.tier == "trace" else "pending",
    }
    product_analysis = None
    monolithic = None

    if case.tier != "trace":
        product_started = time.perf_counter()
        try:
            product_measurement = _measurement(
                lambda: capped_product(
                    case.dfas, circuit, int(config["product_state_limit"]), float(config["product_time_limit_seconds"]),
                    backend=str(config.get("backend", "reference")),
                ),
                config,
            )
            product_metrics = product_measurement.value
            product_analysis = product_metrics.analysis
            record["analysis_status"] = "complete"
            record.update(product_measurement.fields("product"))
            record.update({
                "reachable_product_states": len(product_analysis.transitions),
                "reachable_product_transition_entries": product_metrics.explored_transitions,
                "explored_product_transitions": product_metrics.explored_transitions,
                "reached_profiles": len(product_analysis.profile_witnesses),
                "product_density": len(product_analysis.transitions) / cartesian,
                "profile_density": len(product_analysis.profile_witnesses) / (2 ** len(case.dfas)),
            })

            labels = {circuit.evaluate(dict(zip(product_analysis.names, profile))) for profile in product_analysis.profile_witnesses}
            record["target_accepts_nonempty"] = True in labels
            record["target_constant_on_reached_profiles"] = len(labels) <= 1

            monolithic = target_dfa(product_analysis)
            minimization = _measurement(lambda: minimize_dfa(monolithic, backend=str(config.get("backend", "reference"))), config)
            minimal_states, _ = minimization.value
            record.update(minimization.fields("target_minimization"))
            record.update({
                "minimal_target_states": minimal_states,
                "minimal_target_transition_entries": minimal_states * len(sigma),
            })
            if case.family == "succinctness" and minimal_states < 2 ** len(case.dfas):
                raise AssertionError(f"succinctness invariant failed for {case.case_id}")

            graph = _measurement(
                lambda: (
                    product_analysis.buffer_bound(),
                    product_analysis.memory_growth(),
                    graph_metrics(product_analysis),
                ),
                config,
            )
            bound, (regime, degree), structure = graph.value
            record.update(graph.fields("graph_analysis"))
            record.update({
                "buffer_status": "unbounded" if bound is None else "bounded",
                "buffer_bound": bound,
                "memory_regime": regime,
                "logarithmic_degree": degree,
                "rejecting_states": structure.rejecting_states,
                "rejecting_edges": structure.rejecting_edges,
                "live_rejecting_states": structure.live_rejecting_states,
                "live_rejecting_edges": structure.live_rejecting_edges,
                "live_cyclic_components": structure.live_cyclic_components,
                "live_nonsimple_cyclic_components": structure.live_nonsimple_cyclic_components,
            })

            constraints = _measurement(lambda: difference_sets(product_analysis), config)
            record.update(constraints.fields("support_preprocessing"))
            record["support_difference_sets"] = len(constraints.value)
            support_measurement = _measurement(lambda: minimum_support(product_analysis), config)
            support, nodes = support_measurement.value
            record.update(support_measurement.fields("support_search"))
            record.update({
                "minimum_support": list(support),
                "minimum_support_size": len(support),
                "support_search_nodes": nodes,
            })
            if len(case.dfas) <= int(config["exhaustive_support_max_variables"]):
                exhaustive = _measurement(product_analysis.minimum_support, config)
                if len(exhaustive.value) != len(support) or not product_analysis.sufficient(support):
                    raise AssertionError(f"support solvers disagree for {case.case_id}")
                record.update(exhaustive.fields("exhaustive_support"))
                record["exhaustive_support_size"] = len(exhaustive.value)

            if len(case.dfas) <= int(config["ordinary_support_max_variables"]):
                ordinary = _measurement(lambda: ordinary_support(circuit), config)
                record.update(ordinary.fields("ordinary_support"))
                record["ordinary_support_size"] = len(ordinary.value)
                record["ordinary_support"] = list(ordinary.value)

            synthesis_allowed = (
                len(case.dfas) <= int(config["synthesis_max_variables"])
                and len(product_analysis.profile_witnesses)
                <= int(config["synthesis_max_profiles"])
            )
            if synthesis_allowed:
                synthesis_args = (
                    int(config["synthesis_gate_limit"]),
                    int(config["synthesis_state_limit"]),
                    float(config["synthesis_time_limit_seconds"]),
                )
                reached = _measurement(lambda: exact_gate_count(product_analysis, *synthesis_args), config)
                ordinary_gates = _measurement(lambda: ordinary_gate_count(circuit, *synthesis_args), config)
                record.update(reached.fields("reachable_synthesis"))
                record.update(ordinary_gates.fields("ordinary_synthesis"))
                record.update(_synthesis_fields("reachable", reached.value))
                record.update(_synthesis_fields("ordinary", ordinary_gates.value))

                if reached.value.status == "complete":
                    synthesized = Circuit(reached.value.expression, case.dfas)
                    if (
                        synthesized.gate_count != reached.value.gates
                        or not product_analysis.equivalent(synthesized)[0]
                    ):
                        raise AssertionError(f"synthesis certificate failed for {case.case_id}")
                    record["reachable_synthesized_depth"] = synthesized.depth
                    cegis = _measurement(lambda: cegis_synthesis(product_analysis, *synthesis_args), config)
                    if (
                        cegis.value.synthesis.status != "complete"
                        or cegis.value.synthesis.gates != reached.value.gates
                    ):
                        raise AssertionError(f"CEGIS disagrees for {case.case_id}")
                    record.update(cegis.fields("cegis"))
                    record.update({
                        "cegis_expression": cegis.value.synthesis.expression,
                        "cegis_equivalence_queries": cegis.value.equivalence_queries,
                        "cegis_counterexamples": cegis.value.counterexamples,
                        "cegis_counterexample_profiles": [list(profile) for profile in cegis.value.counterexample_profiles],
                        "cegis_witness_lengths": list(cegis.value.witness_lengths),
                        "cegis_longest_witness": cegis.value.longest_witness,
                    })
                if (
                    reached.value.status == "complete"
                    and ordinary_gates.value.status == "complete"
                ):
                    record["care_set_gate_saving"] = int(ordinary_gates.value.gates) - int(reached.value.gates)

                if len(case.dfas) <= int(config["frontier_max_variables"]):
                    frontier = _measurement(lambda: support_gate_frontier(product_analysis, *synthesis_args), config)
                    record.update(frontier.fields("support_gate_frontier"))
                    record["support_gate_frontier_complete"] = frontier.value.complete
                    record["support_gate_frontier_incomplete_searches"] = frontier.value.incomplete_searches
                    record["support_gate_pareto"] = [
                        {
                            "support": list(point.support),
                            "observations": point.observations,
                            "gates": point.gates,
                            "depth": point.depth,
                            "expression": point.expression,
                        }
                        for point in frontier.value
                    ]

            if len(product_analysis.transitions) <= int(config["ablation_max_reachable_states"]):
                whole_words = _measurement(lambda: ProductAnalysis.build(case.dfas, circuit), config)
                if (
                    whole_words.value.transitions != product_analysis.transitions
                    or set(whole_words.value.profile_witnesses)
                    != set(product_analysis.profile_witnesses)
                ):
                    raise AssertionError(f"product ablation disagrees for {case.case_id}")
                record.update(whole_words.fields("whole_word_witness_product"))

            if component_states <= int(config["ablation_max_component_states"]):
                try:
                    record.update(_analyze_component_minimization(case, minimal_states, config))
                except AnalysisLimitExceeded as error:
                    record.update({
                        "component_minimization_status": f"{error.reason}_limit",
                        "component_minimized_partial_states": error.explored_states,
                        "component_minimized_partial_transitions": error.explored_transitions,
                    })

        except AnalysisLimitExceeded as error:
            record.update({
                "analysis_status": f"{error.reason}_limit",
                "analysis_message": str(error),
                "partial_product_states": error.explored_states,
                "partial_product_transitions": error.explored_transitions,
                "product_seconds_to_limit": time.perf_counter() - product_started,
            })

    online_started = time.perf_counter()
    record["online"] = online_measurements(
        case,
        int(config["measurement_repeats"]),
        float(config["online_minimum_sample_seconds"]),
        monolithic, backend=str(config.get("backend", "reference")),
    )
    record["online_measurement_seconds"] = time.perf_counter() - online_started

    if case.family == "memory" and monolithic is not None:
        kind = str(case.parameters["kind"])
        size = int(case.parameters["size"])
        expected_regime = {
            "bounded_path": "bounded",
            "dead_cycle": "bounded",
            "simple_cycles": "logarithmic",
            "branching_cycle": "linear",
        }[kind]
        expected_bound = size if kind == "bounded_path" else None
        if (
            record["memory_regime"] != expected_regime
            or record["buffer_bound"] != expected_bound
        ):
            raise AssertionError(f"memory generator invariant failed for {case.case_id}")
        if kind == "simple_cycles" and record["logarithmic_degree"] != size:
            raise AssertionError(f"simple-cycle degree failed for {case.case_id}")
        residual = _measurement(lambda: residual_counts(monolithic, int(config["residual_max_h"])), config)
        record.update(residual.fields("residual_enumeration"))
        record["residual_counts"] = residual.value
        record["largest_exact_residual_h"] = int(config["residual_max_h"])
        record["generator_invariant_checked"] = True

    return record


def flatten(record: Mapping[str, object]) -> dict[str, object]:
    flat = {}
    for key, value in record.items():
        if isinstance(value, Mapping):
            for nested, nested_value in value.items():
                if not isinstance(nested_value, (dict, list)):
                    flat[f"{key}_{nested}"] = nested_value
        elif not isinstance(value, list):
            flat[key] = value
    return flat


def write_csv(records: list[dict[str, object]], path: Path) -> None:
    rows = [flatten(record) for record in records]
    fields = sorted({field for row in rows for field in row})

    import io

    handle = io.StringIO(newline="")
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, handle.getvalue())


def _command_version(command: list[str]) -> str | None:
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    output = result.stdout or result.stderr
    return output.splitlines()[0] if output else None


def _host_memory_bytes() -> int | None:
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, OSError, ValueError):
        return None


def environment_record(config: Mapping[str, object]) -> dict[str, object]:
    packages = {}

    for name in ("PyYAML", "setuptools"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None

    return {
        "result_schema_version": RESULT_SCHEMA_VERSION,
        "benchmark_schema_version": BENCHMARK_SCHEMA_VERSION,
        "generator_version": GENERATOR_VERSION,
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "physical_memory_bytes": _host_memory_bytes(),
        "packages": packages,
        "uv": _command_version(["uv", "--version"]),
        "pdflatex": _command_version(["pdflatex", "--version"]),
        "timing_method": (
            "calibrated batches, raw perf_counter and process_time samples, median and interquartile range"
        ),
        "allocation_method": (
            "separate tracemalloc execution of Python allocations only. Retained input objects and peak resident memory are not measured"
        ),
        "resource_limits": {
            "product_states": config["product_state_limit"],
            "product_seconds_per_invocation": config["product_time_limit_seconds"],
            "synthesis_states": config["synthesis_state_limit"],
            "synthesis_seconds_per_search": config["synthesis_time_limit_seconds"],
            "process_memory_bytes": None,
        },
        "config": dict(config),
    }


def _load_cases(output: Path, generate: bool) -> tuple[list[BenchmarkCase], list[dict[str, object]], dict[str, tuple[int, float]]]:
    generated = output / "generated"
    if generate:
        source_cases = default_cases()
        manifest = write_cases(source_cases, generated)
    else:
        manifest = json.loads((generated / "manifest.json").read_text(encoding="utf-8"))
        source_cases = []

    cases = []
    loading = {}

    for index, entry in enumerate(manifest):
        path = output / str(entry["specification"])
        encoded = path.read_bytes()
        if hashlib.sha256(encoded).hexdigest() != entry["sha256"]:
            raise AssertionError(f"specification hash changed for {entry['case_id']}")

        started = time.perf_counter()
        loaded = load_specification(path)
        parse_seconds = time.perf_counter() - started
        if generate:
            source = source_cases[index]
            if loaded.dfas != source.dfas or loaded.traces["input"] != source.trace:
                raise AssertionError(f"serialized benchmark differs for {source.case_id}")
        cases.append(BenchmarkCase(
            str(entry["case_id"]), str(entry["family"]), str(entry["tier"]),
            int(entry["seed"]), loaded.dfas,
            loaded.circuits["target"].expression, loaded.traces["input"],
            dict(entry["parameters"]), str(entry.get("bank_id", entry["case_id"])),
            str(entry.get("circuit_kind", "generated")),
            str(entry.get("trace_kind", "random")),
        ))
        loading[str(entry["case_id"])] = (len(encoded), parse_seconds)

    return cases, manifest, loading


def run(config_path: Path, *, reuse_manifest=False, output=None, backend="reference", resume=False, pdf=True) -> None:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["backend"] = backend
    output = (output or Path("artifacts/synthetic") / backend / ("smoke" if config.get("case_limit") else "full")).resolve()
    results, plots = output / "results", output / "plots"
    cases, manifest, loading = _load_cases(output, not (reuse_manifest or resume))
    if config.get("case_limit"):
        cases = cases[:int(config["case_limit"])]
        manifest = manifest[:len(cases)]
    metadata = provenance(dict(config))
    metadata["manifest_sha256"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    checkpoint = Checkpoint(results / "checkpoint.json", metadata, resume)
    started = time.perf_counter()
    records = []

    for index, (case, entry) in enumerate(zip(cases, manifest), 1):
        print(f"[{index:03d}/{len(cases):03d}] {case.case_id}", flush=True)
        record = checkpoint.get(case.case_id)
        if record is None:
            specification_bytes, parse_seconds = loading[case.case_id]
            record = analyze_case(case, config, specification_bytes=specification_bytes, parse_seconds=parse_seconds, validation=dict(entry.get("validation", {})))
            checkpoint.save(case.case_id, record)
        records.append(record)

    analysis_elapsed = time.perf_counter() - started
    policies = checkpoint.get("policy-reuse")
    if policies is None:
        policies = policy_reuse_experiments(
            cases, tuple(int(value) for value in config["policy_counts"]),
            int(config["measurement_repeats"]), float(config["minimum_sample_seconds"]), backend=backend)
        checkpoint.save("policy-reuse", policies)
    atomic_text(results / "raw.jsonl", "".join(json.dumps(r, sort_keys=True) + "\n" for r in records))
    write_csv(records, results / "summary.csv")
    atomic_json(results / "policy-reuse.json", policies)
    environment = environment_record(config)
    environment.update(metadata=metadata, analysis_elapsed_seconds=analysis_elapsed, resumed=resume)
    atomic_json(results / "environment.json", environment)
    generate_plots(records, policies, plots, pdf=pdf)
    checkpoint.finish()
    print(f"Results: {results}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    config = parser.add_mutually_exclusive_group()
    config.add_argument("--config", type=Path)
    config.add_argument("--smoke", action="store_true")
    parser.add_argument("--backend", choices=("reference", "vectorized"), default="reference")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-pdf", action="store_true")
    parser.add_argument("--reuse-manifest", action="store_true", help="reuse generated YAML inputs already in --output")
    args = parser.parse_args(argv)
    if args.backend == "vectorized":
        try:
            import numpy
        except ModuleNotFoundError:
            parser.error("vectorized mode requires: uv sync --extra experiments")

    path = args.config or CONFIGS / ("smoke.yaml" if args.smoke else "full.yaml")
    run(path.resolve(), reuse_manifest=args.reuse_manifest, output=args.output, backend=args.backend, resume=args.resume, pdf=not args.no_pdf)


if __name__ == "__main__":
    main()
