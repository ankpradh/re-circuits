"""Vectorized product exploration and DFA minimization."""

import time

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from recirc.automata import DFA
from recirc.circuit import Circuit


MASK = np.uint64(0xFFFFFFFFFFFFFFFF)


class Limit(RuntimeError):
    def __init__(self, reason: str, states: int, seconds: float) -> None:
        super().__init__(f"{reason} limit after {states} states in {seconds:.1f}s")
        self.reason = reason
        self.states = states
        self.seconds = seconds


@dataclass
class Bank:
    names: tuple[str, ...]
    sigma: tuple[str, ...]
    tables: tuple[np.ndarray, ...]
    accepting: tuple[np.ndarray, ...]
    initial: np.ndarray

    @classmethod
    def compile(cls, dfas: dict[str, DFA]) -> "Bank":
        if not dfas or len(dfas) > 63:
            raise ValueError("vectorized product analysis requires 1 to 63 components")

        names = tuple(dfas)
        sigma = next(iter(dfas.values())).alphabet
        if any(set(d.alphabet) != set(sigma) for d in dfas.values()):
            raise ValueError("component alphabets differ")

        tables, accepting, initial = [], [], []
        for dfa in dfas.values():
            index = {state: i for i, state in enumerate(dfa.states)}
            tables.append(np.array(
                [[index[dfa.transitions[q][a]] for a in sigma] for q in dfa.states],
                dtype=np.int32,
            ))
            accepting.append(np.array([q in dfa.accepting for q in dfa.states]))
            initial.append(index[dfa.initial])
        return cls(names, sigma, tuple(tables), tuple(accepting), np.array(initial, dtype=np.int32))


def _radix(sizes: list[int]) -> np.ndarray | None:
    """Exact mixed-radix weights when the Cartesian product fits in 62 bits."""
    total = 1
    for size in sizes:
        total *= size
    if total >= 2**62:
        return None
    return np.cumprod([1] + sizes[:-1]).astype(np.int64)


def _keys(digits: np.ndarray, radix: np.ndarray | None, mult: np.ndarray) -> np.ndarray:
    if radix is not None:
        return (digits.astype(np.int64) @ radix).astype(np.uint64)
    acc = np.zeros(len(digits), dtype=np.uint64)
    with np.errstate(over="ignore"):
        for i in range(digits.shape[1]):
            acc = (acc ^ (digits[:, i].astype(np.uint64) + np.uint64(i + 1))) * mult[i]
            acc ^= acc >> np.uint64(29)
    return acc


@dataclass
class Product:
    bank: Bank
    digits: np.ndarray          # N x n component states, in discovery order
    succ: np.ndarray            # N x |Sigma| successor ids
    masks: np.ndarray           # N acceptance vectors as bit masks
    seconds: float


def explore(bank: Bank, state_limit: int, time_limit: float, edge_limit: int = 400_000_000) -> Product:
    started = time.perf_counter()
    n = len(bank.names)
    sizes = [len(t) for t in bank.tables]
    radix = _radix(sizes)
    rng = np.random.default_rng(12345)
    mult = rng.integers(1, 2**63, size=n, dtype=np.uint64) | np.uint64(1)
    frontier = bank.initial[None, :].copy()
    layers = [frontier]
    visited = np.sort(_keys(frontier, radix, mult))
    total = 1
    sigma = len(bank.sigma)
    if state_limit * sigma > edge_limit:
        state_limit = edge_limit // sigma

    while len(frontier):
        if time.perf_counter() - started > time_limit:
            raise Limit("time", total, time.perf_counter() - started)

        found_keys, found_rows = [], []
        chunk = max(1, 2_000_000 // (sigma * n))

        for lo in range(0, len(frontier), chunk):
            part = frontier[lo:lo + chunk]
            succ = np.empty((len(part) * sigma, n), dtype=np.int32)
            for i, table in enumerate(bank.tables):
                succ[:, i] = table[part[:, i]].reshape(-1)
            keys, first = np.unique(_keys(succ, radix, mult), return_index=True)
            pos = np.searchsorted(visited, keys)
            pos[pos == len(visited)] = 0
            fresh = visited[pos] != keys
            found_keys.append(keys[fresh])
            found_rows.append(succ[first[fresh]])

        keys = np.concatenate(found_keys)
        keys, first = np.unique(keys, return_index=True)
        frontier = np.concatenate(found_rows)[first]
        if not len(frontier):
            break

        total += len(frontier)
        if total > state_limit:
            raise Limit("state", total, time.perf_counter() - started)
        if time.perf_counter() - started > time_limit:
            raise Limit("time", total, time.perf_counter() - started)

        layers.append(frontier)
        visited = np.sort(np.concatenate([visited, keys]))

    digits = np.concatenate(layers)
    keys = _keys(digits, radix, mult)
    order = np.argsort(keys)
    sorted_keys = keys[order]
    succ = np.empty((len(digits), sigma), dtype=np.int32)

    for a in range(sigma):
        target = np.empty_like(digits)
        for i, table in enumerate(bank.tables):
            target[:, i] = table[digits[:, i], a]
        positions = np.searchsorted(sorted_keys, _keys(target, radix, mult))
        if np.any(positions == len(sorted_keys)):
            raise AssertionError("product key collision: missing successor")
        successors = order[positions]
        # Successor checks establish closure and completeness from the initial tuple.
        if radix is None and not np.array_equal(digits[successors], target):
            raise AssertionError("product key collision: successor tuple differs")
        succ[:, a] = successors

    masks = np.zeros(len(digits), dtype=np.int64)

    for i, accepting in enumerate(bank.accepting):
        masks |= accepting[digits[:, i]].astype(np.int64) << i

    return Product(bank, digits, succ, masks, time.perf_counter() - started)


def circuit_labels(product: Product, circuit: Circuit) -> np.ndarray:
    """Evaluate the circuit once per distinct acceptance vector."""
    names = product.bank.names
    unique, inverse = np.unique(product.masks, return_inverse=True)
    values = np.array([circuit.evaluate({name: bool((int(m) >> i) & 1) for i, name in enumerate(names)}) for m in unique])
    return values[inverse]


def reachable_vectors(product: Product) -> np.ndarray:
    """R+: acceptance vectors of states reached by nonempty words."""
    return np.unique(product.masks[np.unique(product.succ)])


def minimize(succ: np.ndarray, accept: np.ndarray, time_limit: float) -> tuple[np.ndarray, int]:
    """Moore refinement returning (class per state, number of classes)."""
    started = time.perf_counter()
    rng = np.random.default_rng(777)
    mult = rng.integers(1, 2**63, size=succ.shape[1] + 1, dtype=np.uint64) | np.uint64(1)
    _, classes = np.unique(accept, return_inverse=True)
    classes = classes.reshape(-1).astype(np.int64)
    count = int(classes.max()) + 1

    while True:
        if time.perf_counter() - started > time_limit:
            raise Limit("minimize-time", count, time.perf_counter() - started)
        with np.errstate(over="ignore"):
            sig = classes.astype(np.uint64) * mult[0]
            for a in range(succ.shape[1]):
                h = classes[succ[:, a]].astype(np.uint64) * mult[a + 1]
                sig = (sig ^ h) * np.uint64(0x9E3779B97F4A7C15)
                sig ^= sig >> np.uint64(31)
        _, refined = np.unique(sig, return_inverse=True)
        refined = refined.astype(np.int64)
        new_count = int(refined.max()) + 1
        if new_count == count:
            break
        classes, count = refined, new_count

    rep = np.zeros(count, dtype=np.int64)
    rep[classes] = np.arange(len(classes))
    if not np.array_equal(accept[rep][classes], accept):
        raise AssertionError("minimization collision: acceptance")

    for a in range(succ.shape[1]):
        if not np.array_equal(classes[succ[:, a]], classes[succ[rep[classes], a]]):
            raise AssertionError("minimization collision: transitions")

    return classes, count


def quotient(product: Product, accept: np.ndarray, classes: np.ndarray, count: int, name: str) -> DFA:
    rep = np.zeros(count, dtype=np.int64)
    rep[classes] = np.arange(len(classes))
    sigma = product.bank.sigma
    table = classes[product.succ[rep]]
    states = tuple(f"m{c}" for c in range(count))
    transitions = {
        states[c]: {a: states[int(table[c, j])] for j, a in enumerate(sigma)}
        for c in range(count)
    }
    accepting = frozenset(states[c] for c in range(count) if accept[rep[c]])
    return DFA(name, sigma, states, states[int(classes[0])], accepting, transitions)


def _sufficient(vectors: np.ndarray, labels: np.ndarray, mask: int) -> bool:
    keys = (vectors & mask) * 2 + labels
    return len(np.unique(keys)) == len(np.unique(vectors & mask))


def minimum_support(vectors: np.ndarray, labels: np.ndarray, candidates: list[int], time_limit: float = 60.0) -> tuple[list[int], bool]:
    """Minimum sufficient subset of candidate indices on R+ (exact if True)."""
    started = time.perf_counter()
    labels = labels.astype(np.int64)
    full = sum(1 << i for i in candidates)
    forced = [i for i in candidates if not _sufficient(vectors, labels, full & ~(1 << i))]
    free = [i for i in candidates if i not in forced]
    base = sum(1 << i for i in forced)

    for size in range(len(free) + 1):
        for extra in combinations(free, size):
            if time.perf_counter() - started > time_limit:
                return candidates, False

            if _sufficient(vectors, labels, base | sum(1 << i for i in extra)):
                return sorted(forced + list(extra)), True

    return candidates, True


def minimal_table(product: Product, accept: np.ndarray, classes: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Transition table, acceptance, and initial class of the minimal DFA."""
    rep = np.zeros(count, dtype=np.int64)
    rep[classes] = np.arange(len(classes))
    return classes[product.succ[rep]], accept[rep], int(classes[0])


def _dag_longest(n: int, src: np.ndarray, dst: np.ndarray, weight: np.ndarray, start: np.ndarray) -> int | None:
    """Longest vertex-weighted path from a start vertex, or None if cyclic."""
    indeg = np.bincount(dst, minlength=n)
    best = np.where(start, weight, -1).astype(np.int64)
    order = np.argsort(src, kind="stable")
    src, dst = src[order], dst[order]
    offsets = np.searchsorted(src, np.arange(n + 1))
    layer = np.flatnonzero(indeg == 0)
    seen = 0

    while len(layer):
        seen += len(layer)
        spans = [np.arange(offsets[v], offsets[v + 1]) for v in layer]
        edges = np.concatenate(spans) if spans else np.zeros(0, dtype=np.int64)
        if not len(edges):
            break

        s, d = src[edges], dst[edges]
        reach = best[s] >= 0
        np.maximum.at(best, d[reach], best[s[reach]] + weight[d[reach]])
        np.subtract.at(indeg, d, 1)
        cand = np.unique(d)
        layer = cand[indeg[cand] == 0]

    if seen != n:
        return None

    return max(int(best.max()), 0) if n else 0


def pending_memory(table: np.ndarray, accept: np.ndarray) -> dict[str, object]:
    """Pending-length bound and pending-information regime (Algorithm 2)."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    n, sigma = table.shape
    src = np.repeat(np.arange(n), sigma)
    dst = table.reshape(-1)
    reached = np.zeros(n, dtype=bool)
    reached[dst] = True
    coreach = accept.copy()

    while True:
        grow = np.zeros(n, dtype=bool)
        grow[src[coreach[dst]]] = True
        grow |= coreach
        if grow.sum() == coreach.sum():
            break
        coreach = grow

    live = np.zeros(n, dtype=bool)
    live[src[coreach[dst]]] = True

    def graph(vertices: np.ndarray):
        keep = vertices[src] & vertices[dst]
        ids = -np.ones(n, dtype=np.int64)
        ids[vertices] = np.arange(vertices.sum())
        return int(vertices.sum()), ids[src[keep]], ids[dst[keep]], reached[vertices]

    rejecting = ~accept
    m, s, d, start = graph(rejecting)
    buffer_bound = _dag_longest(m, s, d, np.ones(m, dtype=np.int64), start)
    m, s, d, start = graph(rejecting & live)
    live_bound = _dag_longest(m, s, d, np.ones(m, dtype=np.int64), start)
    result = {
        "buffer_bound": buffer_bound, "live_bound": live_bound,
        "rejecting_states": int(rejecting.sum()),
        "live_rejecting_states": m,
    }
    if live_bound is not None:
        return result | {"regime": "bounded", "degree": None}

    matrix = csr_matrix((np.ones(len(s)), (s, d)), shape=(m, m))
    count, comp = connected_components(matrix, directed=True, connection="strong")
    size = np.bincount(comp, minlength=count)
    loop = np.zeros(count, dtype=bool)
    loop[comp[s[s == d]]] = True
    cyclic = (size > 1) | loop
    internal = comp[s] == comp[d]
    out = np.bincount(s[internal], minlength=m)
    if np.any(cyclic[comp] & (out != 1)):
        return result | {"regime": "linear", "degree": None}

    cs, cd = comp[s[~internal]], comp[d[~internal]]
    pairs = np.unique(cs * count + cd)
    degree = _dag_longest(count, pairs // count, pairs % count, cyclic.astype(np.int64), np.ones(count, dtype=bool))

    return result | {"regime": "logarithmic", "degree": degree}


class Monolith:
    """Minimal target DFA over integer states."""

    def __init__(self, table: np.ndarray, accept: np.ndarray, initial: int, sigma: tuple[str, ...]) -> None:
        self.array = table
        self.accept = accept
        self.initial = initial
        self.alphabet = sigma
        self.index = {a: i for i, a in enumerate(sigma)}
        self.rows = table.tolist()
        self.accepting = frozenset(np.flatnonzero(accept).tolist())
        n = len(table)
        src = np.repeat(np.arange(n), len(sigma))
        dst = table.reshape(-1)
        coreach = accept.copy()

        while True:
            grow = coreach.copy()
            grow[src[coreach[dst]]] = True
            if grow.sum() == coreach.sum():
                break
            coreach = grow

        live = np.zeros(n, dtype=bool)
        live[src[coreach[dst]]] = True
        self.live = live

    def __len__(self) -> int:
        return len(self.rows)

    def step(self, state: int, symbol: str) -> int:
        return self.rows[state][self.index[symbol]]


@dataclass
class Reach:
    states: int
    complete: bool
    vectors: np.ndarray
    seconds: float


def explore_reach(bank: Bank, state_limit: int, time_limit: float) -> Reach:
    """Reachable product size and R+ without storing transitions.

    Visited keys are kept as a few sorted runs merged like a binary counter,
    so memory is about 8 bytes per state. Keys are exact mixed-radix codes.
    """
    started = time.perf_counter()
    n = len(bank.names)
    sizes = [len(t) for t in bank.tables]
    radix = _radix(sizes)
    if radix is None:
        raise ValueError("reachability-only exploration needs exact keys")

    sigma = len(bank.sigma)
    acc = [a.astype(np.int64) << i for i, a in enumerate(bank.accepting)]
    frontier = bank.initial[None, :].copy()
    runs = [np.sort(_keys(frontier, radix, None))]
    total = 1
    vectors: set[int] = set()
    chunk = max(1, 2_000_000 // (sigma * n))
    complete = True

    while len(frontier):
        found_keys, found_rows = [], []
        for lo in range(0, len(frontier), chunk):
            part = frontier[lo:lo + chunk]
            succ = np.empty((len(part) * sigma, n), dtype=np.int32)
            for i, table in enumerate(bank.tables):
                succ[:, i] = table[part[:, i]].reshape(-1)
            masks = np.zeros(len(succ), dtype=np.int64)
            for i in range(n):
                masks |= acc[i][succ[:, i]]
            vectors.update(np.unique(masks).tolist())
            keys, first = np.unique(_keys(succ, radix, None), return_index=True)
            fresh = np.ones(len(keys), dtype=bool)
            for run in runs:
                pos = np.searchsorted(run, keys)
                pos[pos == len(run)] = 0
                fresh &= run[pos] != keys
            found_keys.append(keys[fresh])
            found_rows.append(succ[first[fresh]])

        keys, first = np.unique(np.concatenate(found_keys), return_index=True)
        frontier = np.concatenate(found_rows)[first]
        total += len(frontier)
        runs.append(keys)

        while len(runs) > 1 and len(runs[-2]) <= 2 * len(runs[-1]):
            last = runs.pop()
            runs[-1] = np.sort(np.concatenate([runs[-1], last]))

        if total > state_limit or time.perf_counter() - started > time_limit:
            complete = False
            break

    return Reach(total, complete, np.array(sorted(vectors), dtype=np.int64), time.perf_counter() - started)


class VectorizedStates:
    def __init__(self, machines):
        self.names = tuple(machines)
        dfas = tuple(machines.values())
        self.index = {a: i for i, a in enumerate(dfas[0].alphabet)} if dfas else {}
        rows, accept, initial = [], [], []
        for dfa in dfas:
            if set(dfa.alphabet) != set(self.index):
                raise ValueError("component alphabets differ")

            ids = {s: len(rows) + i for i, s in enumerate(dfa.states)}
            initial.append(ids[dfa.initial])
            rows.extend([[ids[dfa.step(s, a)] for a in self.index] for s in dfa.states])
            accept.extend(s in dfa.accepting for s in dfa.states)
        self.table = np.array(rows, dtype=np.int64)
        self.accepting = np.array(accept, dtype=bool)
        self.initial = np.array(initial, dtype=np.int64)
        for array in (self.table, self.accepting, self.initial):
            array.flags.writeable = False
        self.states = self.initial.copy()

    def fresh(self) -> "VectorizedStates":
        """Share compiled tables and start from the initial states."""
        result = object.__new__(type(self))
        result.names, result.index = self.names, self.index
        result.table, result.accepting, result.initial = self.table, self.accepting, self.initial
        result.states = self.initial.copy()
        return result

    def step(self, symbol):
        if not self.names:
            return ()
        if symbol not in self.index:
            raise ValueError(f"unknown input symbol: {symbol}")
        self.states = self.table[self.states, self.index[symbol]]
        return tuple(bool(v) for v in self.accepting[self.states])
