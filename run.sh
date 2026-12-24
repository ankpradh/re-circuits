#!/bin/sh
set -eu
artifact_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
project_dir=$artifact_dir
python="$artifact_dir/.venv/bin/python"
backend=vectorized
cd "$artifact_dir"

usage() {
    echo 'Usage: ./run.sh {smoke|reproduce|full|timings|synthetic|case-study|recirc} [options]'
    echo 'synthetic, case-study, and recirc forward options to the existing CLI.'
    echo 'See README.md and RESULTS.md for experiments, limits, and expected results.'
}

mode=${1:-reproduce}
if [ "$#" -gt 0 ]; then shift; fi
case "$mode" in
    --help|-h|help) usage; exit 0 ;;
    smoke|reproduce|full|timings)
        if [ "$#" -ne 0 ]; then usage >&2; exit 2; fi ;;
    synthetic|case-study|recirc) ;;
    *) usage >&2; exit 2 ;;
esac
if [ ! -x "$python" ]; then
    echo 'See README.md for setup.' >&2
    exit 1
fi

recirc() {
    "$python" -m recirc "$@"
}

out="$artifact_dir/results/$mode/$backend"
case "$mode" in
    smoke)
        "$python" -m unittest discover -s "$project_dir/tests" -v
        recirc run "$project_dir/examples/running-example.yaml" target --all-traces --backend "$backend"
        recirc analyze "$project_dir/examples/running-example.yaml" target --backend "$backend"
        recirc synthetic --smoke --backend "$backend" --output "$out/synthetic" --no-pdf
        recirc case-study --quick --backend "$backend" --output "$out/case" \
            --state-limit 1000 --reach-limit 0 --time-limit 2 --traces 5 --seeds 1 \
            --residual-h 0 --skip-sweep --skip-growth --no-pdf
        ;;
    reproduce)
        recirc synthetic --backend "$backend" --output "$out/synthetic" --no-pdf
        recirc case-study --backend "$backend" --output "$out/case" --no-pdf \
            --state-limit 2000000 --reach-limit 0 --time-limit 60 --residual-h 0
        echo "Local results written to $out"
        ;;
    full)
        recirc synthetic --backend "$backend" --output "$out/synthetic"
        recirc case-study --backend "$backend" --output "$out/case"
        ;;
    timings)
        recirc synthetic --backend "$backend" --output "$out/synthetic"
        recirc case-study --backend "$backend" --output "$out/case" --skip-growth \
            --state-limit 8000000 --reach-limit 0
        ;;
    synthetic)
        recirc synthetic --backend "$backend" --output "$out" "$@"
        ;;
    case-study)
        recirc case-study --backend "$backend" --output "$out" "$@"
        ;;
    recirc)
        recirc "$@"
        ;;
esac
