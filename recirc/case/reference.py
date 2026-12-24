"""Case-study analysis without NumPy or SciPy."""

from collections import deque
from itertools import combinations
import time

from recirc.analysis import AnalysisLimitExceeded, capped_product, future_live_states, minimize_dfa, ordinary_support, residual_counts, target_dfa
from recirc.automata import DFA


class ReferenceMonolith:
    def __init__(self, dfa):
        self.dfa = dfa
        self.initial, self.accepting, self.alphabet = dfa.initial, dfa.accepting, dfa.alphabet
        live = future_live_states(dfa)
        self.live = {q: q in live for q in dfa.states}

    def step(self, state, symbol):
        return self.dfa.step(state, symbol)

    def __len__(self):
        return len(self.dfa.states)


def reach_only(sub, state_limit, seconds):
    started = time.perf_counter()
    machines = tuple(sub.values())
    sigma = machines[0].alphabet
    initial = tuple(d.initial for d in machines)
    seen, queue, vectors = {initial}, deque([initial]), set()
    
    while queue:
        if time.perf_counter() - started > seconds:
            return len(seen), False, vectors, time.perf_counter() - started
        
        state = queue.popleft()
        for a in sigma:
            target = tuple(d.step(q, a) for d, q in zip(machines, state))
            vectors.add(tuple(q in d.accepting for d, q in zip(machines, target)))
            if target not in seen:
                if len(seen) >= state_limit:
                    return len(seen), False, vectors, time.perf_counter() - started
                seen.add(target)
                queue.append(target)
    
    return len(seen), True, vectors, time.perf_counter() - started


def support(record, circuit, names, vectors, seconds):
    started = time.perf_counter()
    boolean = ordinary_support(circuit)
    candidates = tuple(names.index(n) for n in boolean)
    labelled = [(v, circuit.evaluate(dict(zip(names, v)))) for v in vectors]
    record.update(reachable_vectors=len(vectors),
                  cube_vectors=2**len(names),
                  accepting_vectors=sum(label for _, label in labelled),
                  boolean_support=list(boolean))
    selected, exact = candidates, False
    
    for size in range(len(candidates) + 1):
        for subset in combinations(candidates, size):
            if time.perf_counter() - started > seconds:
                break
            labels = {}
            for v, label in labelled:
                key = tuple(v[i] for i in subset)
                if key in labels and labels[key] != label:
                    break
                labels[key] = label
            else:
                selected, exact = subset, True
                break
        if exact or time.perf_counter() - started > seconds:
            break
    
    record.update(minimum_support=[names[i] for i in selected],
                  minimum_support_exact=exact,
                  dropped=[n for n in boolean if names.index(n) not in selected])


def analyze(record, sub, circuit, state_limit, time_limit, residual_h, support_seconds, reach_limit):
    from recirc.case.analysis import memory_profile
    started = time.perf_counter()
    
    try:
        product = capped_product(sub, circuit, state_limit, time_limit).analysis
    except AnalysisLimitExceeded as exc:
        record.update(status=f"limit:{exc.reason}",
                      product_states=exc.explored_states,
                      product_exact=False,
                      product_seconds=time.perf_counter() - started)
        
        if reach_limit:
            count, complete, vectors, elapsed = reach_only(sub, reach_limit, time_limit)
            record.update(reach_states=count, reach_complete=complete, reach_seconds=elapsed)
            if complete:
                record.update(product_states=count, product_exact=True)
                support(record, circuit, tuple(sub), vectors, support_seconds)
        
        return record
    
    record.update(product_states=len(product.transitions),
                  product_exact=True,
                  product_seconds=time.perf_counter() - started)
    
    support(record, circuit, tuple(sub), product.profile_witnesses, support_seconds)
    dfa = target_dfa(product)
    started = time.perf_counter()
    
    try:
        count, classes = minimize_dfa(dfa, time_limit_seconds=time_limit)
    except AnalysisLimitExceeded:
        record.update(status="limit:minimize", minimize_seconds=time.perf_counter() - started)
        return record
    
    record.update(status="complete",
                  minimal_states=count,
                  monolithic_transitions=count*len(dfa.alphabet),
                  minimize_seconds=time.perf_counter() - started)
    
    representatives = {c: q for q, c in classes.items()}
    states = tuple(str(c) for c in range(count))
    table = {str(c): {a: str(classes[dfa.step(q, a)]) for a in dfa.alphabet} for c, q in representatives.items()}
    quotient = DFA("minimal", dfa.alphabet, states, str(classes[dfa.initial]), frozenset(str(classes[q]) for q in dfa.accepting), table)
    started = time.perf_counter()
    
    record.update({f"target_{k}": v for k, v in memory_profile(quotient).items()})
    record["memory_seconds"] = time.perf_counter() - started
    record["target_bits"] = ([r["state_bits"] for r in residual_counts(quotient, residual_h, budget=400000)] if count <= 50000 else None)
    record["_quotient"] = ReferenceMonolith(quotient)
    return record
