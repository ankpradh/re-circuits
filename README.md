# Runtime Enforcement Circuits

Runtime Enforcement Circuits implementation in Python 3 (`recirc`).

## Method

To enforce a Boolean combination of regular properties at runtime, `recirc` sends each
input event to every component delay enforcer and adds it to a shared buffer. After each
event, a release from an enforcer generates an acceptance bit which is evaluated by the
Boolean circuit. If the result is `1`, `recirc` releases the buffered input in order.

## Try it on a trace

With `uv` and Python 3.10 or newer, run these commands from the repository root.
A `target` circuit is provided in the [example file](examples/running-example.yaml).

```sh
uv sync --locked
uv run --locked recirc run examples/running-example.yaml target --trace paper
```

The `release` column shows what the circuit lets through at each step, and
`pending` shows what it's still holding. Change `--trace paper` to pick another
trace, or use `--all-traces` to run each one from a fresh state. If your alphabet
uses single characters, you can type the input directly with `--word babbabab`.

## Run your own circuit

Save this as `spec.yaml` and run it with the command below. The DFA `P` accepts
prefixes ending in `a`. For this trace, the first `b` waits, `ba` comes out together,
and the last `b` stays pending.

```yaml
alphabet: [a, b]
automata:
  P:
    states: [p0, p1]
    initial: p0
    accepting: [p1]
    transitions:
      p0: {a: p1}
      p1: {b: p0}
circuits:
  target: "P"
traces:
  demo: [b, a, b]
```

```sh
uv run --locked recirc run spec.yaml target --trace demo
```

All automata share the `alphabet` declared in the specification. Omitted transitions are self-loops.

Circuit expressions support `~`, `&`, `|`, parentheses, and the constants `True`
and `False`. A circuit can also be specified as a directed acyclic graph with
named `gates` and an `output`, as in [`target_dag`](examples/running-example.yaml#L41-L46).
Named traces can contain multi-character symbols from the alphabet.

## Analyze a circuit

Use the `analyze` command for the reachable product size, buffer bound, memory growth,
gate count and depth, and minimum sufficient set of component observations.
`--compare` checks whether two circuits produce the same releases on every input.
In this example, `bba` is a counterexample.

```sh
uv run --locked recirc analyze examples/running-example.yaml target --compare p_or_r
```

The default backend is `reference`.
The `vectorized` backend uses NumPy and SciPy from the `experiments` extra.

```sh
uv run --locked --extra experiments recirc analyze examples/running-example.yaml target --backend vectorized
```

## Tests and paper experiments

Run the test suite with both backends enabled.

```sh
uv run --locked --extra experiments python -m unittest discover -s tests -v
```

The paper's experiments use Python 3.12.13. With the setup below, `sh run.sh smoke`
runs a short end-to-end check. [RESULTS.md](RESULTS.md) describes the saved results,
the paper figures, and the larger runs.

```sh
uv sync --locked --python 3.12.13 --extra experiments --no-install-project
sh run.sh reproduce
```
