"""Second implementation for independent, complete lower-cut and path checks."""
from itertools import chain
import json
from pathlib import Path


def as_sets(f):
    out = tuple(frozenset(c) for c in f)
    assert all(len(a) == len(b) for a, b in zip(f, out, strict=True))
    return out


def indices(f):
    return sorted({abs(a)-1 for a in chain.from_iterable(f)})


def pivot(f, i):
    x = i + 1
    p = [a-{x} for a in f if x in a]
    q = [a-{-x} for a in f if -x in a]
    raw = [a for a in f if not a.intersection({x, -x})]
    raw.extend(a | b for a in p for b in q)
    unique = {a for a in raw if a.isdisjoint(-t for t in a)}
    g = tuple(c for c in unique if not any(d < c for d in unique))
    return g, [len(g), sum(map(len, g)), len(raw), sum(map(len, raw))], len(p)*len(q)


def verify_cut(start, axis, bound, cut):
    """Reject a single missing, extra, mistyped, mispriced, terminal or dipped prefix."""
    table = {tuple(k): v for k, v in cut}
    assert len(table) == len(cut)
    initial = (len(start), sum(map(len, start)))[axis % 2]
    assert initial < bound
    stack = [((), start)]
    probes = 0
    while stack:
        path, f = stack.pop()
        assert f and frozenset() not in f
        assert (len(f), sum(map(len, f)))[axis % 2] >= initial
        assert path in table
        values = table.pop(path)
        keys = indices(f)
        assert len(keys) == len(values)
        for i, v in zip(keys, values, strict=True):
            probes += 1
            g, m, _ = pivot(f, i)
            assert type(v) is int and v == m[axis]
            if v < bound:
                stack.append((path+(i,), g))
    assert not table
    return probes


def verify_path(start, path):
    f = start
    peak = [len(f), sum(map(len, f))]*2
    for row in path["steps"]:
        i = row[0]
        assert f and frozenset() not in f and i in indices(f)
        f, costs, pairs = pivot(f, i)
        assert row == [i, *costs, pairs]
        peak = list(map(max, peak, costs))
    assert not f and peak == path["peak"]
    w = path["model"]
    assert len(w) == 12 and all(type(a) is bool for a in w)
    signs = {(i+1)*(1 if bit else -1) for i, bit in enumerate(w)}
    assert all(c & signs for c in start)


def verify(instance, data):
    f = as_sets(instance)
    verify_path(f, data["joint"])
    verify_path(f, data["greedy"])
    for axis, cut in enumerate(data["cuts"]):
        b = data["joint"]["peak"][axis]
        assert cut["excluded_max"] == b - 1
        assert cut["probes"] == verify_cut(f, axis, b, cut["nodes"])
    assert len(data["cuts"]) == 4


if __name__ == "__main__":
    from operations import instance
    verify(instance(), json.loads(Path(__file__).with_name("check.json").read_bytes()))
    print("PASS")
