"""Correctness checks and matched online-execution measurements."""

import hashlib
import json

from recirc.automata import DFA
from recirc.enforcement import CircuitEnforcer, DirectEnforcer, DFAEnforcer
from recirc.synthetic.generators import BenchmarkCase
from recirc.measurement import measure
from recirc.online import prepare_combiner_streaming, prepare_component_streaming, prepare_circuit_streaming, prepare_monolithic_streaming


def digest_blocks(blocks: list[tuple[str, ...]]) -> str:
    encoded = json.dumps(blocks, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _reference_circuit(case: BenchmarkCase) -> tuple[str, dict[str, object]]:
    enforcer = CircuitEnforcer.from_dfas(case.dfas, case.circuit)
    blocks = []
    maximum_pending = 0
    maximum_release = 0

    for symbol in case.trace:
        step = enforcer.step(symbol)
        blocks.append(step.release)
        maximum_pending = max(maximum_pending, len(step.pending))
        maximum_release = max(maximum_release, len(step.release))

    return digest_blocks(blocks), {
        "rounds": len(case.trace),
        "release_rounds": sum(bool(block) for block in blocks),
        "released_symbols": sum(map(len, blocks)),
        "maximum_pending": maximum_pending,
        "maximum_release": maximum_release,
    }


def _direct_digest(case: BenchmarkCase) -> str:
    enforcer = DirectEnforcer(case.dfas, case.circuit)
    return digest_blocks([enforcer.step(symbol) for symbol in case.trace])


def _legacy_monolithic_digest(dfa: DFA, case: BenchmarkCase) -> str:
    enforcer = DFAEnforcer(dfa)
    return digest_blocks([enforcer.step(symbol) for symbol in case.trace])


def online_measurements(case: BenchmarkCase, repeats: int, minimum_sample_seconds: float, monolithic: DFA | None, *, backend: str = "reference") -> dict[str, object]:
    """Check reference semantics and measure matched streaming modes."""
    expected, reference_metrics = _reference_circuit(case)
    direct = _direct_digest(case)
    if expected != direct:
        raise AssertionError(f"circuit and direct releases differ for {case.case_id}")

    output = dict(reference_metrics)
    output.update({
        "digest": expected,
        "direct_digest": direct,
        "direct_matches": True,
    })

    component_measurements = []
    observed = case.circuit.observed_components

    for name, dfa in case.dfas.items():
        plan = prepare_component_streaming(dfa, backend=backend)
        measurement = measure(lambda plan=plan: plan.execute(case.trace), repeats=repeats, minimum_sample_seconds=minimum_sample_seconds)
        component_measurements.append({
            "name": name,
            "observed": name in observed,
            **measurement.fields("execution"),
            "release_rounds": measurement.value.release_rounds,
            "released_symbols": measurement.value.released_symbols,
            "unreleased_symbols": measurement.value.unreleased_symbols,
        })

    combiner_plan = prepare_combiner_streaming(case.dfas, case.circuit, case.trace, backend=backend)
    combiner_measurement = measure(lambda: combiner_plan.execute(case.trace), repeats=repeats, minimum_sample_seconds=minimum_sample_seconds)
    if combiner_measurement.value.digest != expected:
        raise AssertionError(f"combiner-side releases differ for {case.case_id}")

    output["parallel_component_measurements"] = component_measurements
    output.update(combiner_measurement.fields("parallel_serial_combiner"))

    serial_seconds = combiner_measurement.wall_median

    for scope, selected in (
        ("full", component_measurements),
        ("observed", [row for row in component_measurements if row["observed"]]),
    ):
        component_seconds = [float(row["execution_seconds_median"]) for row in selected]
        count = len(component_seconds)
        total = sum(component_seconds)
        balanced = total / count if count else 0.0
        critical = max(component_seconds, default=0.0)
        sequential_total = total + serial_seconds
        balanced_total = balanced + serial_seconds
        critical_total = critical + serial_seconds
        prefix = f"ideal_parallel_{scope}"
        output.update({
            f"{prefix}_component_count": count,
            f"{prefix}_component_seconds_sum": total,
            f"{prefix}_component_seconds_mean": balanced,
            f"{prefix}_component_seconds_max": critical,
            f"{prefix}_component_imbalance": critical / balanced if balanced else 1.0,
            f"{prefix}_sequential_seconds": sequential_total,
            f"{prefix}_balanced_seconds": balanced_total,
            f"{prefix}_critical_path_seconds": critical_total,
            f"{prefix}_balanced_speedup": sequential_total / balanced_total if balanced_total else 1.0,
            f"{prefix}_critical_path_speedup": sequential_total / critical_total if critical_total else 1.0,
        })

    mode_parameters = {
        "black_box_full": (False, True),
        "black_box_observed": (True, True),
        "white_box_observed": (True, False),
    }

    for label, (observed_only, black_box_components) in mode_parameters.items():
        setup = measure(
            lambda: prepare_circuit_streaming(case.dfas, case.circuit, observed_only=observed_only, black_box_components=black_box_components, backend=backend),
            repeats=repeats, minimum_sample_seconds=minimum_sample_seconds,
        )
        plan = setup.value
        function = lambda: plan.execute(case.trace, collect_behavior=False)
        measurement = measure(function, repeats=repeats, minimum_sample_seconds=minimum_sample_seconds)
        if measurement.value.digest != expected:
            raise AssertionError(f"streaming releases differ for {case.case_id}")
        output.update(setup.fields(f"{label}_setup"))
        output.update(measurement.fields(label))
        profile = plan.execute(case.trace, profile_phases=True, collect_behavior=True)
        for field in (
            "component_seconds", "circuit_seconds", "buffer_seconds",
            "recording_seconds", "round_latency_median_seconds",
            "round_latency_p95_seconds",
        ):
            output[f"{label}_{field}"] = getattr(profile, field)
        if label == "black_box_full":
            for field in (
                "unreleased_symbols", "release_size_median", "release_size_p95",
                "maximum_pending_payload_bytes", "maximum_pending_python_bytes",
                "release_delay_median", "release_delay_p95",
                "release_delay_maximum",
            ):
                output[field] = getattr(profile, field)

    output["circuit_events_per_second"] = len(case.trace) / float(output["black_box_full_seconds_median"]) if case.trace else None

    if monolithic is not None:
        legacy = _legacy_monolithic_digest(monolithic, case)
        if legacy != expected:
            raise AssertionError(f"monolithic releases differ for {case.case_id}")
        mono_setup = measure(lambda: prepare_monolithic_streaming(monolithic), repeats=repeats, minimum_sample_seconds=minimum_sample_seconds)
        mono_plan = mono_setup.value
        mono_measurement = measure(lambda: mono_plan.execute(case.trace, collect_behavior=False), repeats=repeats, minimum_sample_seconds=minimum_sample_seconds)
        if mono_measurement.value.digest != expected:
            raise AssertionError(f"matched monolithic releases differ for {case.case_id}")
        output.update(mono_setup.fields("monolithic_setup"))
        output.update(mono_measurement.fields("monolithic"))
        profile = mono_plan.execute(case.trace, profile_phases=True, collect_behavior=True)
        for field in (
            "component_seconds", "circuit_seconds", "buffer_seconds",
            "recording_seconds", "round_latency_median_seconds",
            "round_latency_p95_seconds",
        ):
            output[f"monolithic_{field}"] = getattr(profile, field)
        output["monolithic_digest"] = legacy
        output["monolithic_matches"] = True

    return output
