"""Run case studies with --backend and --output."""

import argparse
import csv
import importlib
import json
import statistics
import time

from pathlib import Path

from recirc.case.analysis import analyze_policy, memory_profile, replay, timing, timing_sessions
from recirc.experiment_io import Checkpoint, atomic_json, atomic_text, provenance, compile_figure
from recirc.case.dsl import CaseStudy

STUDIES = ("ehr", "ics", "oauth")


def _mean_sd(values: list[float]) -> tuple[float, float]:
    return statistics.fmean(values), statistics.pstdev(values) if len(values) > 1 else 0.0


def components(study: CaseStudy) -> list[dict[str, object]]:
    rows = []
    for r in study.requirements:
        m = memory_profile(r.dfa)
        rows.append({
            "name": r.name, "states": len(r.dfa.states),
            "transitions": len(r.dfa.states) * len(r.dfa.alphabet),
            "kind": r.kind, "source": r.source, "summary": r.summary,
            "regime": m["regime"], "degree": m["degree"], "live_bound": m["live_bound"],
        })
    
    return rows


def policies(study: CaseStudy, args, checkpoint) -> list[dict[str, object]]:
    rows = []
    for policy in study.policies:
        if args.policy and policy.name not in args.policy:
            continue
        saved = checkpoint.get("policy:" + policy.name)
        
        if saved is not None:
            rows.append(saved)
            continue
        
        started = time.perf_counter()
        record = analyze_policy(
            study, policy, state_limit=args.state_limit, time_limit=args.time_limit,
            residual_h=args.residual_h, reach_limit=args.reach_limit, backend=args.backend,
        )
        
        quotient = record.pop("_quotient", None)
        record["source"] = policy.source
        record["summary"] = policy.summary
        runs = [
            replay(study, policy, quotient, study.workload(seed, args.traces), backend=args.backend)
            for seed in range(1, args.seeds + 1)
        ]
        
        for key in ("released_fraction", "complete_fraction", "delay_mean",
                    "delay_p95", "delayed_fraction"):
            record[f"replay_{key}"], record[f"replay_{key}_sd"] = _mean_sd(
                [run[key] for run in runs])
        
        record["replay_delay_max"] = max(run["delay_max"] for run in runs)
        record["replay_max_pending"] = max(run["max_pending"] for run in runs)
        record["replay_events"] = sum(run["events"] for run in runs)
        record["replay_traces"] = sum(run["traces"] for run in runs)
        record["replay_held_dead"] = sum(run["held_dead"] for run in runs)
        record["replay_held_live"] = sum(run["held_live"] for run in runs)
        mismatches = [run["mismatches"] for run in runs]
        record["replay_mismatches"] = None if None in mismatches else sum(mismatches)
        if record["replay_mismatches"]:
            raise AssertionError(f"{study.key}:{policy.name} replay mismatch")
        
        kinds = sorted({k for run in runs for k in run["admitted"]})
        record["admitted"] = {
            k: statistics.fmean(run["admitted"][k] for run in runs if k in run["admitted"])
            for k in kinds
        }
        
        if not args.skip_timing:
            sessions = timing_sessions(study.workload(99, args.traces), args.timing_events)
            record.update(timing(study, policy, quotient, sessions, backend=args.backend))
        
        record["wall_seconds"] = time.perf_counter() - started
        print(f"  {policy.name:16s} {record['status']:12s} product={record['product_states']}"
              f" min={record.get('minimal_states')} drop={record.get('dropped')}"
              f" regime={record.get('target_regime')} ({record['wall_seconds']:.0f}s)",
              flush=True)
        
        rows.append(record)
        checkpoint.save("policy:" + policy.name, record)
    
    return rows


def sweep(study: CaseStudy, args, checkpoint) -> list[dict[str, object]]:
    rows = []
    for value in study.sweep_values:
        saved = checkpoint.get(f"sweep:{value}")
        if saved is not None:
            rows.append(saved)
            continue
        
        scaled = study.sweep(value)
        policy = next(p for p in scaled.policies if p.name == study.sweep_policy)
        record = analyze_policy(
            scaled, policy, state_limit=args.state_limit, time_limit=args.time_limit,
            residual_h=0, reach_limit=args.reach_limit, backend=args.backend,
        )
        
        quotient = record.pop("_quotient", None)
        record["scale"] = value
        if not args.skip_timing:
            sessions = timing_sessions(scaled.workload(99, args.traces), args.timing_events)
            record.update(timing(scaled, policy, quotient, sessions, backend=args.backend))
        
        print(f"  sweep {value}: comps={record['component_states']} product="
              f"{record['product_states']} {record['status']} min={record.get('minimal_states')}",
              flush=True)
        
        rows.append(record)
        checkpoint.save(f"sweep:{value}", record)
    
    return rows


def growth(study: CaseStudy, args, checkpoint) -> list[dict[str, object]]:
    """Add one requirement at a time to the study's largest policy."""
    from recirc.case.dsl import Policy
    rows = []
    for step, (label, expression) in enumerate(study.growth, 1):
        saved = checkpoint.get(f"growth:{step}")
        if saved is not None:
            rows.append(saved)
            continue
        
        policy = Policy(label, expression, "growth", "")
        record = analyze_policy(
            study, policy, state_limit=args.state_limit, time_limit=args.time_limit,
            residual_h=0, reach_limit=args.reach_limit, backend=args.backend,
        )
        
        record.pop("_quotient", None)
        record["step"] = step
        print(f"  growth {step:2d} {label:10s} comps={record['component_states']:5d} "
              f"product={record['product_states']} {record['status']} "
              f"reach={record.get('reach_complete')} min={record.get('minimal_states')}",
              flush=True)
        
        rows.append(record)
        checkpoint.save(f"growth:{step}", record)
    
    return rows


def growth_plot(study: CaseStudy, rows, out: Path, *, pdf=True) -> None:
    def coords(key, keep):
        return " ".join(f"({r['step']},{r[key]})" for r in rows
                        if r.get(key) is not None and keep(r))
    
    exact = lambda r: r.get("product_exact", False)
    capped = lambda r: not exact(r)
    series = [
        ("plotblue, mark=o", coords("component_states", lambda r: True),
         "components $\\sum|Q_i|$"),
        ("plotred, mark=star", coords("product_states", exact), "reachable product"),
        ("plotgreen, mark=+", coords("minimal_states", lambda r: True), "minimal DFA"),
        ("plotred, only marks, mark=triangle*", coords("product_states", capped),
         "exploration cap reached"),
    ]
    
    labels = ",".join("{" + r["policy"].replace("|", "$\\lor$").replace("-", "$\\neg$") + "}" for r in rows)
    plots = "".join(f"\\addplot+[{o}] coordinates {{{c}}};\n\\addlegendentry{{{l}}}\n" for o, c, l in series if c)
    doc = (
        "\\documentclass[tikz,border=3pt]{standalone}\n\\usepackage{pgfplots}\n"
        "\\pgfplotsset{compat=1.18}\n"
        "\\definecolor{plotblue}{RGB}{0,83,151}\\definecolor{plotred}{RGB}{180,53,31}"
        "\\definecolor{plotgreen}{RGB}{0,111,80}\n"
        "\\begin{document}\\begin{tikzpicture}\n"
        "\\begin{axis}[width=10cm,height=6cm,ymode=log,ylabel={states},grid=major,"
        f"xtick={{1,...,{len(rows)}}},xticklabels={{{labels}}},"
        "xticklabel style={rotate=45,anchor=east,font=\\small},"
        "legend style={at={(0.5,1.03)},anchor=south,legend columns=2,font=\\small}]\n"
        + plots + "\\end{axis}\\end{tikzpicture}\\end{document}\n"
    )
    
    path = out / "growth.tex"
    atomic_text(path, doc)
    compile_figure(path, pdf=pdf)



def sweep_plot(study: CaseStudy, sweeps, out: Path, *, pdf=True) -> None:
    def coords(key, only_complete=False):
        return " ".join(
            f"({r['scale']},{r[key]})" for r in sweeps
            if r.get(key) is not None
            and (not only_complete or r.get("product_exact", False)))
    
    series = [
        ("plotblue, mark=o", coords("component_states"), "component states $\\sum|Q_i|$"),
        ("plotred, mark=star", coords("product_states", True), "reachable product"),
        ("plotgreen, mark=+", coords("minimal_states"), "minimal DFA"),
    ]
    
    capped = [r for r in sweeps if not r.get("product_exact", False)]
    plots = "".join(
        f"\\addplot+[{o}] coordinates {{{c}}};\n\\addlegendentry{{{l}}}\n"
        for o, c, l in series if c)
    
    if capped:
        plots += ("\\addplot+[plotred, only marks, mark=triangle*] coordinates {"
                  + " ".join(f"({r['scale']},{r['product_states']})" for r in capped)
                  + "};\n\\addlegendentry{exploration cap reached}\n")
    
    doc = (
        "\\documentclass[tikz,border=3pt]{standalone}\n\\usepackage{pgfplots}\n"
        "\\pgfplotsset{compat=1.18}\n"
        "\\definecolor{plotblue}{RGB}{0,83,151}\\definecolor{plotred}{RGB}{180,53,31}"
        "\\definecolor{plotgreen}{RGB}{0,111,80}\n"
        "\\begin{document}\\begin{tikzpicture}\n"
        "\\begin{axis}[width=9cm,height=6cm,ymode=log,xlabel={scale $s$ ("
        + study.sweep_label + ")},ylabel={states},grid=major,"
        "legend style={at={(0.5,1.03)},anchor=south,legend columns=2,font=\\small},"
        "xtick=data]\n" + plots + "\\end{axis}\\end{tikzpicture}\\end{document}\n"
    )
    
    path = out / "sweep.tex"
    atomic_text(path, doc)
    compile_figure(path, pdf=pdf)



def _json(value):
    if isinstance(value, (set, frozenset, tuple)):
        return list(value)
    
    raise TypeError(type(value))


def _csv(pols):
    import io
    stream = io.StringIO(newline="")
    keys = sorted({k for row in pols for k, v in row.items() if not isinstance(v, (dict, list))})
    writer = csv.DictWriter(stream, fieldnames=keys)
    writer.writeheader()
    writer.writerows({k: v for k, v in row.items() if k in keys and not isinstance(v, (dict, list))} for row in pols)
    return stream.getvalue()


def _compatible(left, right):
    for key in ("schema_version", "dependencies", "python", "platform"):
        if left.get(key) != right.get(key):
            return False
    
    keys = ("study", "backend", "state_limit", "time_limit", "reach_limit")
    return all(left["settings"].get(k) == right["settings"].get(k) for k in keys)


def load_results(out):
    data = json.loads((out / "results.json").read_text())
    if "metadata" not in data:
        raise ValueError("Legacy results have no provenance. Regenerate them before rebuilding outputs")
    
    for mode in ("normal", "growth"):
        checkpoint = out / f"{mode}-checkpoint.json"
        if checkpoint.exists() and not json.loads(checkpoint.read_text()).get("complete"):
            raise ValueError(f"Unfinished {mode} run: resume it before rebuilding outputs")
    
    grow = None
    if (out / "growth.json").exists():
        growth_data = json.loads((out / "growth.json").read_text())
        if not isinstance(growth_data, dict) or not _compatible(data["metadata"], growth_data.get("metadata", {})):
            raise ValueError("Normal and growth results have incompatible provenance or analysis settings")
        
        grow = growth_data["rows"]
    
    return data, grow


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Run case studies with independent-session timing.")
    parser.add_argument("studies", nargs="*", default=list(STUDIES))
    parser.add_argument("--backend", choices=("reference", "vectorized"), default="reference")
    parser.add_argument("--output", type=Path, help="output root (study subdirectories are added)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-pdf", action="store_true", help="write TeX sources only")
    parser.add_argument("--policy", action="append", help="select a policy (repeatable)")
    parser.add_argument("--state-limit", type=float)
    parser.add_argument("--time-limit", type=float)
    parser.add_argument("--reach-limit", type=float, help="reachability fallback state cap (0 disables)")
    parser.add_argument("--traces", type=int)
    parser.add_argument("--seeds", type=int)
    parser.add_argument("--residual-h", type=int)
    parser.add_argument("--timing-events", type=int)
    parser.add_argument("--skip-timing", action="store_true")
    parser.add_argument("--skip-sweep", action="store_true")
    parser.add_argument("--skip-growth", action="store_true", help="omit requirement-growth experiments")
    
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--growth", action="store_true")
    mode.add_argument("--from-results", action="store_true",
                      help="rebuild CSV and figures from saved results")
    parser.add_argument("--quick", action="store_true", help="small defaults, overridden by explicit limits")
    args = parser.parse_args(argv)
    defaults = (dict(state_limit=200000, time_limit=60, reach_limit=1000000, traces=50,
                     seeds=2, residual_h=3, timing_events=2000) if args.quick else
                dict(state_limit=12000000, time_limit=1800, reach_limit=150000000, traces=300,
                     seeds=5, residual_h=6, timing_events=20000))
    
    for key, value in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    
    if any(k not in STUDIES for k in args.studies):
        parser.error("studies must be ehr, ics, or oauth")
    
    import math
    for key in defaults:
        value = getattr(args, key)
        if not math.isfinite(value) or value < (0 if key in ("residual_h", "reach_limit") else 1):
            parser.error(f"invalid --{key.replace('_', '-')}")
    
    args.state_limit, args.reach_limit = int(args.state_limit), int(args.reach_limit)
    if args.resume and args.from_results:
        parser.error("--resume applies to experiments, not --from-results")
    if args.growth and args.policy:
        parser.error("--policy selects normal policies, not growth steps")
    if args.backend == "vectorized":
        try:
            import numpy
            import scipy
        except ModuleNotFoundError:
            parser.error("vectorized mode requires: uv sync --extra experiments")
    
    root = (args.output or Path("artifacts/case") / args.backend / ("quick" if args.quick else "full")).resolve()
    for key in args.studies:
        started = time.perf_counter()
        study = importlib.import_module(f"recirc.case.{key}").build()
        if args.policy and set(args.policy) - {p.name for p in study.policies}:
            parser.error(f"unknown policy for {key}")
        out = root / key
        
        if args.from_results:
            data, grow = load_results(out)
            comps, pols, sweeps = data["components"], data["policies"], data["sweep"]
        else:
            settings = {k: v for k, v in vars(args).items() if k not in ("output", "resume", "no_pdf", "from_results", "studies", "quick")}
            settings["study"] = key
            metadata = provenance(settings)
            checkpoint = Checkpoint(out / ("growth-checkpoint.json" if args.growth else "normal-checkpoint.json"), metadata, args.resume)
            if args.growth:
                rows = growth(study, args, checkpoint)
                atomic_json(out / "growth.json", {"metadata": metadata, "rows": rows})
                growth_plot(study, rows, out, pdf=not args.no_pdf)
                checkpoint.finish()
                continue
            comps = components(study)
            pols = policies(study, args, checkpoint)
            sweeps = [] if args.skip_sweep else sweep(study, args, checkpoint)
            data = dict(study=key, title=study.title, sigma=list(study.sigma), components=comps,
                        policies=pols, sweep=sweeps, metadata=metadata,
                        seconds=time.perf_counter() - started)
            atomic_json(out / "results.json", data)
            grow = None
            
            if not args.skip_growth and not args.policy and study.growth:
                grow = growth(study, args, checkpoint)
                growth_metadata = provenance(dict(settings, growth=True))
                atomic_json(out / "growth.json", {"metadata": growth_metadata, "rows": grow})
        
        atomic_text(out / "policies.csv", _csv(pols))
        if sweeps:
            sweep_plot(study, sweeps, out, pdf=not args.no_pdf)
        else:
            for suffix in ("tex", "pdf"):
                (out / f"sweep.{suffix}").unlink(missing_ok=True)
        
        if grow:
            growth_plot(study, grow, out, pdf=not args.no_pdf)
        
        if not args.from_results:
            checkpoint.finish()
            if grow:
                atomic_json(out / "growth-checkpoint.json", {
                    "metadata": growth_metadata, "complete": True,
                    "rows": {f"growth:{r['step']}": r for r in grow},
                })
        
        print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
