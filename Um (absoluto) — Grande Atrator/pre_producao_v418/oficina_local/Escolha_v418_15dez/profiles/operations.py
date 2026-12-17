"""Finite list operations from the two PR sources. Internal literals are +/- (i+1)."""
from collections import Counter
from heapq import heappop, heappush
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
PR = HERE.parent / "pr"
WEIGHT = PR / "OPesoEOGradienteNegativo.lean"
TRANSPORT = PR / "OTransporteDoDesenho.lean"
RESOLUTION = HERE.parents[1] / "Existencia_v418_15dez" / "head" / "OFechoTruncado.lean"
AXES = ("clean_clauses", "clean_literals", "raw_clauses", "raw_literals")


def instance():
    body = WEIGHT.read_text(encoding="utf8").split("def semDescida : Fm :=")[1].split("theorem")[0]
    rows = json.loads(re.sub(r"\((\d+), (true|false)\)", r"[\1,\2]", body))
    return tuple(tuple((i + 1) if b else -(i + 1) for i, b in row) for row in rows)


def weights(f):
    return len(f), sum(map(len, f))


def live(f):
    return sorted({abs(a) - 1 for c in f for a in c})


def terminal(f):
    return not f or () in f


def morre(f, i):
    x = i + 1
    keep = tuple(c for c in f if x not in c and -x not in c)
    plus = [tuple(a for a in c if a != x) for c in f if x in c]
    minus = [tuple(a for a in c if a != -x) for c in f if -x in c]
    # List.dedup retains the last occurrence.
    res = tuple(tuple(dict.fromkeys(reversed(c + d)))[::-1] for c in plus for d in minus)
    return keep + res, len(res), plus


def enxuga(f):
    acc = []
    for c in reversed(f):
        s = set(c)
        if any(-a in s for a in s) or any(t <= s for _, t in acc):
            continue
        acc = [(e, t) for e, t in acc if not s <= t]
        acc.append((c, s))
    return tuple(c for c, _ in reversed(acc))


def nomeia(n, d):
    assert all(1 <= abs(a) <= n for a in d)
    return ((-(n + 1),) + d,) + tuple((n + 1, -a) for a in d)


def step(f, i):
    raw, pairs, frame = morre(f, i)
    g = enxuga(raw)
    return g, weights(g) + weights(raw), pairs, frame


def sat(f, w):
    return all(any(w[abs(a)-1] == (a > 0) for a in c) for c in f)


def replay(f, order, n):
    g = enxuga(f)
    initial = weights(g)
    peak = list(initial * 2)
    steps, stack = [], []
    for i in order:
        assert not terminal(g) and i in live(g)
        g, costs, pairs, frame = step(g, i)
        steps.append([i, *costs, pairs])
        stack.append((i, frame))
        peak = list(map(max, peak, costs))
    assert terminal(g)
    model = None
    if not g:
        model = [False] * n
        for i, frame in reversed(stack):
            model[i] = not sat(frame, model)
        assert sat(f, model)
    return dict(initial=initial, steps=steps, peak=peak, model=model,
                terminal="empty_clause" if g else "empty_formula",
                clean_clock=initial[0]+sum(r[1] for r in steps),
                raw_clock=initial[0]+sum(r[3] for r in steps),
                executed_pairs=sum(r[5] for r in steps))


def search(f, axis=None, limits=None):
    """Minimum bottleneck search on prefixes, or a constructive search under a cap."""
    q = [(0, (), f)]
    costs = Counter()
    cut = []
    while q:
        score, path, g = heappop(q)
        if terminal(g):
            return dict(path=path, score=score, costs=dict(costs), cut=cut)
        costs["expanded"] += 1
        values = []
        for i in live(g):
            h, m, pairs, _ = step(g, i)
            costs["probes"] += 1
            costs["pairs"] += pairs
            costs["raw_literals"] += m[3]
            if limits is not None and any(x > y for x, y in zip(m, limits, strict=True)):
                continue
            if axis is not None:
                values.append(m[axis])
                new = max(score, m[axis])
            else:
                new = 0
            heappush(q, (new, path + (i,), h))
        if axis is not None:
            cut.append([score, path, values])
    raise ValueError("no terminal under the caps")


def greedy(f):
    order = []
    probes = pairs = 0
    while not terminal(f):
        candidates = []
        for i in live(f):
            h, cost, n, _ = step(f, i)
            candidates.append((cost, i, h))
            probes += 1
            pairs += n
        _, pivot, f = min(candidates)
        order.append(pivot)
    return order, dict(probes=probes, pairs=pairs)
