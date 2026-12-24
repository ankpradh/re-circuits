"""Command-line interface for YAML-specified enforcement circuits."""

import argparse
import importlib
import sys

from pathlib import Path

import recirc.constants as const
import recirc.strings as msg

from recirc.common import Word
from recirc.enforcement import CircuitEnforcer
from recirc.product import ProductAnalysis
from recirc.specification import load_specification


def _word(word: Word) -> str:
    if not word:
        return msg.EMPTY_DISPLAY
    
    return "".join(word) if all(len(symbol) == 1 for symbol in word) else " ".join(word)


def _print_trace(name: str, trace: Word, spec, circuit, backend="reference") -> None:
    print(msg.TRACE_LINE.format(name=name))
    print(msg.RUN_HEADER)
    
    executor = CircuitEnforcer.from_dfas(spec.dfas, circuit, backend=backend)
    prefix: Word = const.EMPTY_WORD
    
    for i, step in enumerate(executor.run(trace), 1):
        prefix += (step.event,)
        profile = "".join(str(int(bit)) for bit in step.profile)
        blocks = "(" + ",".join(_word(block) for block in step.component_releases) + ")"
        print(
            i,
            step.event,
            _word(prefix),
            profile,
            blocks,
            int(step.circuit_value),
            _word(step.release),
            _word(step.output),
            _word(step.pending),
        )


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print("Usage: recirc {run,analyze,synthetic,case-study} ...\n\n"
              "  run SPEC CIRCUIT           Enforce a YAML trace or word\n"
              "  analyze SPEC CIRCUIT       Analyze a YAML circuit\n"
              "  synthetic [OPTIONS]        Run synthetic experiments\n"
              "  case-study [STUDIES] ...   Run ehr, ics, oauth experiments\n\n"
              "Use MODE --help for options.")
        return

    if argv[0] in ("synthetic", "case-study"):
        folder = "synthetic" if argv[0] == "synthetic" else "case"
        module = f"recirc.{folder}.run"
        try:
            workflow = importlib.import_module(module)
        except ModuleNotFoundError as exc:
            if exc.name not in (f"recirc.{folder}", module):
                raise
            raise SystemExit(
                f"{argv[0]} is a repository workflow. From re-circuits/, run: "
                f"uv run python -m recirc {argv[0]} (followed by your options)."
            ) from exc
        workflow.main(argv[1:])
        return

    parser = argparse.ArgumentParser(description=msg.CLI_DESCRIPTION)
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser(const.RUN_COMMAND, help=msg.RUN_HELP)
    run.add_argument("specification", type=Path, help=msg.SPECIFICATION_HELP)
    run.add_argument("circuit", help=msg.CIRCUIT_HELP)
    trace_choice = run.add_mutually_exclusive_group()
    
    trace_choice.add_argument("--trace", help=msg.TRACE_HELP)
    trace_choice.add_argument("--all-traces", action="store_true", help=msg.ALL_TRACES_HELP)
    trace_choice.add_argument("--word", help=msg.WORD_HELP)

    analyze = subparsers.add_parser(const.ANALYZE_COMMAND, help=msg.ANALYZE_HELP)
    analyze.add_argument("specification", type=Path, help=msg.SPECIFICATION_HELP)
    analyze.add_argument("circuit", help=msg.CIRCUIT_HELP)
    analyze.add_argument("--compare", help=msg.COMPARE_HELP)

    for command in (run, analyze):
        command.add_argument("--backend", choices=("reference", "vectorized"), default="reference")

    analyze.add_argument("--state-limit", type=int, default=50000)
    analyze.add_argument("--time-limit", type=float, default=30)

    args = parser.parse_args(argv)
    if args.backend == "vectorized":
        try:
            import numpy
        except ModuleNotFoundError as exc:
            parser.error("vectorized mode requires: uv sync --extra experiments")

    spec = load_specification(args.specification)
    
    if args.circuit not in spec.circuits:
        parser.error(msg.UNKNOWN_CIRCUIT_ERROR.format(name=args.circuit))
    
    circuit = spec.circuits[args.circuit]

    if args.command == const.RUN_COMMAND:
        if args.word is not None:
            if any(len(symbol) != 1 for symbol in spec.alphabet):
                parser.error(msg.WORD_LENGTH_ERROR)
            traces = {msg.AD_HOC_TRACE_NAME: tuple(args.word)}
        
        elif args.all_traces:
            traces = spec.traces
        
        elif args.trace is not None:
            if args.trace not in spec.traces:
                parser.error(msg.UNKNOWN_TRACE_ERROR.format(name=args.trace))
            traces = {args.trace: spec.traces[args.trace]}
        
        else:
            traces = dict(list(spec.traces.items())[:1])
        
        if not traces:
            parser.error(msg.NO_TRACE_ERROR)
        
        for name, trace in traces.items():
            if any(symbol not in spec.alphabet for symbol in trace):
                parser.error(msg.TRACE_ALPHABET_ERROR)
            _print_trace(name, trace, spec, circuit, args.backend)
        
        return

    from recirc.analysis import capped_product, AnalysisLimitExceeded

    if args.state_limit < 1 or args.time_limit <= 0:
        parser.error("analysis limits must be positive")

    try:
        analysis = capped_product(spec.dfas, circuit, args.state_limit, args.time_limit, backend=args.backend).analysis
    except AnalysisLimitExceeded as exc:
        raise SystemExit(str(exc)) from exc

    growth, degree = analysis.memory_growth()
    bound = analysis.buffer_bound()
    
    print(msg.CIRCUIT_LINE.format(name=args.circuit, expression=circuit.expression))
    print(msg.GATES_LINE.format(count=circuit.gate_count))
    print(msg.DEPTH_LINE.format(depth=circuit.depth))
    print(msg.OBSERVED_LINE.format(names=", ".join(sorted(circuit.observed_components)) or msg.NO_SUPPORT_DISPLAY))
    print(msg.STATES_LINE.format(count=len(analysis.transitions)))
    print(msg.PROFILES_LINE.format(count=len(analysis.profile_witnesses)))
    print(msg.BUFFER_LINE.format(bound=bound if bound is not None else msg.UNBOUNDED_DISPLAY))
    print(msg.GROWTH_LINE.format(growth=growth))
    if degree is not None:
        print(msg.DEGREE_LINE.format(degree=degree))
    
    print(msg.SUPPORT_LINE.format(names=", ".join(analysis.minimum_support()) or msg.NO_SUPPORT_DISPLAY))
    
    if args.compare:
        if args.compare not in spec.circuits:
            parser.error(msg.UNKNOWN_COMPARISON_ERROR.format(name=args.compare))
        
        equal, witness = analysis.equivalent(spec.circuits[args.compare])
        print(msg.EQUIVALENCE_LINE.format(name=args.compare, equal=equal))
        
        if witness is not None:
            print(msg.WITNESS_LINE.format(word=_word(witness)))
