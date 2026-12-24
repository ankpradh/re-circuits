"""PGFPlots figures compiled from the measured result records."""

import math

from pathlib import Path
from typing import Mapping

from recirc.experiment_io import atomic_text, compile_figure
from recirc.measurement import percentile


COLORS = ("plotblue", "plotred", "plotgreen", "plotpurple")
MARKS = ("o", "star", "+", "x")
LEGEND = (
    "legend style={at={(0.02,0.98)},anchor=north west,"
    "draw=black!75,fill=white,rounded corners=1pt,"
    "font=\\small,inner sep=3pt},legend cell align=left"
)


def _number(value: int | float) -> str:
    return f"{value:.10g}"


def _document(axis_options: str, series: list[tuple[str, str, str]]) -> str:
    plots = []

    for options, coordinates, label in series:
        plots.append(
            f"\\addplot+[{options}] coordinates {{{coordinates}}};\n"
            f"\\addlegendentry{{{label}}}\n"
        )

    return (
        "\\documentclass[tikz,border=3pt]{standalone}\n"
        "\\usepackage{pgfplots}\n"
        "\\usetikzlibrary{plotmarks}\n"
        "\\pgfplotsset{compat=1.18}\n"
        "\\definecolor{plotblue}{RGB}{0,83,151}\n"
        "\\definecolor{plotred}{RGB}{180,53,31}\n"
        "\\definecolor{plotgreen}{RGB}{0,111,80}\n"
        "\\definecolor{plotpurple}{RGB}{112,56,140}\n"
        "\\begin{document}\n"
        "\\begin{tikzpicture}\n"
        f"\\begin{{axis}}[{axis_options}]\n"
        + "".join(plots)
        + "\\end{axis}\n"
        "\\end{tikzpicture}\n"
        "\\end{document}\n"
    )


def _scatter(records: list[dict[str, object]], x_key: str, columns: tuple[tuple[str, str], ...], xlabel: str, ylabel: str, *, log_x: bool, log_y: bool, y_scale: float = 1.0, x_ticks: tuple[int, ...] | None = None) -> str:
    options = [
        "width=12cm", "height=7cm", "scale only axis",
        f"xlabel={{{xlabel}}}", f"ylabel={{{ylabel}}}",
        "grid=major", LEGEND,
        "enlarge x limits=0.05", "enlarge y limits=0.08",
    ]
    if log_x:
        options.append("xmode=log")
    if x_ticks is not None:
        labels = ",".join(str(tick) for tick in x_ticks)
        options.append(f"xtick={{{labels}}}")
        options.append(f"xticklabels={{{labels}}}")
    if log_y:
        options.append("ymode=log")
    else:
        options.append("ymin=0")
    series = []
    plotted_y = []

    for index, (key, label) in enumerate(columns):
        points = []
        has_errors = False
        for record in records:
            flat = dict(record)
            online = record.get("online")
            if isinstance(online, Mapping):
                flat.update({f"online_{name}": value for name, value in online.items()})
            x, y = flat.get(x_key), flat.get(key)
            if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
                continue
            scaled_y = y * y_scale
            if (log_x and x <= 0) or (log_y and scaled_y <= 0):
                continue
            samples = flat.get(key.removesuffix("_median") + "_samples") if key.endswith("_median") else None
            if samples and percentile(samples, 0.75) > percentile(samples, 0.25):
                lower = (y - percentile(samples, 0.25)) * y_scale
                upper = (percentile(samples, 0.75) - y) * y_scale
                points.append(f"({_number(x)},{_number(scaled_y)}) += (0,{_number(upper)}) -= (0,{_number(lower)})")
                has_errors = True
            else:
                points.append(f"({_number(x)},{_number(scaled_y)})")
            plotted_y.append(scaled_y)
        error_options = ",error bars/y dir=both,error bars/y explicit" if has_errors else ""
        series.append((
            f"only marks,mark={MARKS[index]},mark size=2.7pt{error_options},"
            f"mark options={{solid,line width=0.9pt,"
            f"fill={'white' if index == 0 else COLORS[index]}}},"
            f"color={COLORS[index]}",
            " ".join(points), label,
        ))

    if y_scale != 1.0 and plotted_y and log_y:
        first = math.ceil(math.log10(min(plotted_y)))
        last = math.floor(math.log10(max(plotted_y)))
        ticks = [10.0 ** exponent for exponent in range(first, last + 1)]
        options.append("scaled y ticks=false")
        options.append("ytick={" + ",".join(_number(tick) for tick in ticks) + "}")
        options.append("yticklabels={" + ",".join(_number(tick) for tick in ticks) + "}")

    return _document(",\n".join(options), series)


def _memory_curves(records: list[dict[str, object]]) -> str:
    selected = [
        record for record in records
        if record["family"] == "memory" and record["seed"] == 83
        and record["parameters"]["kind"] in {
            "dead_cycle", "simple_cycles", "branching_cycle"
        }
        and record["parameters"]["size"] in {1, 2}
    ]
    labels = {
        ("dead_cycle", 1): "dead cycle",
        ("simple_cycles", 1): "one simple cycle",
        ("simple_cycles", 2): "two simple cycles",
        ("branching_cycle", 1): "branching cycle",
    }
    series = []

    for index, record in enumerate(selected):
        key = (record["parameters"]["kind"], record["parameters"]["size"])
        points = " ".join(f"({row['h']},{row['state_bits']})" for row in record["residual_counts"])
        series.append((
            f"mark={MARKS[index]},mark size=2.5pt,very thick,"
            f"mark options={{solid,line width=0.9pt,"
            f"fill={'white' if index == 0 else COLORS[index]}}},"
            f"color={COLORS[index]}",
            points, labels[key],
        ))

    options = (
        "width=12cm,height=7cm,scale only axis,"
        "xlabel={Pending length bound $h$},ylabel={State bits},"
        "xmin=0,ymin=0,grid=major,"
        + LEGEND
    )

    return _document(options, series)


def _policy_curves(rows: list[dict[str, object]]) -> str:
    selected = [
        row for row in rows
        if row["case_id"] == "correlated-n8-q16-a8-s41"
        and row["policy_family"] == "independent"
    ]
    columns = (
        ("shared_all_execution_seconds_median", "shared bank"),
        ("independent_execution_seconds_median", "independent executions"),
    )
    series = []

    for index, (key, label) in enumerate(columns):
        points = " ".join(
            f"({row['policies']},{_number(float(row[key]) * 1000.0)})"
            for row in sorted(selected, key=lambda item: int(item["policies"]))
        )
        series.append((
            f"mark={MARKS[index]},mark size=2.5pt,very thick,"
            f"mark options={{solid,line width=0.9pt,"
            f"fill={'white' if index == 0 else COLORS[index]}}},"
            f"color={COLORS[index]}",
            points, label,
        ))

    options = (
        "width=12cm,height=7cm,scale only axis,"
        "xlabel={Number of policies $K$},ylabel={Execution time (ms)},"
        "xmin=1,ymin=0,grid=major," + LEGEND
    )

    return _document(options, series)


def generate_plots(records: list[dict[str, object]], policies: list[dict[str, object]], directory: Path, *, pdf: bool = True) -> list[Path]:
    """Write TeX figures and optionally compile their PDFs."""
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    definitions = {
        "state-space": _scatter(
            records, "component_states",
            (("reachable_product_states", "reachable product"),
             ("minimal_target_states", "minimal target DFA")),
            "Component states (total)", "States", log_x=True, log_y=True,
        ),
        "offline-time": _scatter(
            records, "reachable_product_states",
            (("product_seconds_median", "product construction"),
             ("support_search_seconds_median", "support search")),
            "Reachable product states", "Time (ms)",
            log_x=True, log_y=True, y_scale=1000.0,
            x_ticks=(10, 100, 1000, 10000),
        ),
        "online-time": _scatter(
            records, "trace_length",
            (("online_black_box_full_seconds_median", "circuit enforcer"),
             ("online_monolithic_seconds_median", "monolithic DFA enforcer")),
            "Trace length (events)", "Time (ms)",
            log_x=True, log_y=True, y_scale=1000.0,
            x_ticks=(256, 512, 1024, 4096),
        ),
        "parallel-estimate": _scatter(
            records, "component_count",
            (("online_ideal_parallel_observed_balanced_speedup", "equal-cost estimate"),
             ("online_ideal_parallel_observed_critical_path_speedup", "critical-path estimate")),
            "Component enforcers $n$", "Estimated speedup",
            log_x=False, log_y=False,
        ),
        "support-reduction": _scatter(
            records, "reached_profiles",
            (("ordinary_support_size", "ordinary Boolean support"),
             ("minimum_support_size", "minimum sufficient support")),
            "Reached acceptance profiles", "Observed components", log_x=True, log_y=False,
        ),
        "residual-memory": _memory_curves(records),
        "residual-count": _scatter(
            [
                {
                    "h": row["h"],
                    "residual_states": row["residual_states"],
                    "family_index": index,
                }
                for index, record in enumerate(records)
                if record["family"] == "memory" and record["seed"] == 83
                and record["parameters"]["kind"] == "branching_cycle"
                for row in record["residual_counts"]
            ],
            "h", (("residual_states", "branching-cycle residuals"),),
            "Pending length bound $h$", "Residual states",
            log_x=False, log_y=True,
        ),
        "gate-care-set": _scatter(
            [
                record for record in records
                if record.get("ordinary_synthesis_status") == "complete"
                and record.get("reachable_synthesis_status") == "complete"
            ],
            "ordinary_minimum_gate_count",
            (("reachable_minimum_gate_count", "$R^+$ minimum"),),
            "Full-cube minimum gates", "Reached-profile minimum gates",
            log_x=False, log_y=False,
        ),
        "policy-reuse": _policy_curves(policies),
    }
    pdfs = []

    for name, source in definitions.items():
        tex_path = directory / f"{name}.tex"
        atomic_text(tex_path, source)
        compile_figure(tex_path, pdf=pdf)
        if pdf:
            pdfs.append(tex_path.with_suffix(".pdf"))

    return pdfs
