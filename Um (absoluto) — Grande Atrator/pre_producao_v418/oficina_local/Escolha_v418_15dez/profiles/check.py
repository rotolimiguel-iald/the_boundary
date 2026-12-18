"""Rebuild the receipt with Python 3.14, no third-party libraries."""
from collections import Counter
from hashlib import sha1, sha256
from itertools import combinations, product
from pathlib import Path
from random import Random
import json
import sys

from operations import (
    AXES, HERE, PR, RESOLUTION, WEIGHT, TRANSPORT, enxuga, greedy, instance,
    live, morre, nomeia, replay, sat, search, step, terminal, weights,
)
from verify import verify, verify_cut, as_sets


def sources():
    pr_file = PR / "PR1.json"
    pr = json.loads(pr_file.read_bytes())
    for p in [WEIGHT, TRANSPORT]:
        b = p.read_bytes()
        git_hash = sha1(f"blob {len(b)}\0".encode()+b).hexdigest()
        assert [v for k,v in pr["diff"].items() if k.endswith("/"+p.name)] == [git_hash]
    assert "(tira i true C ++ tira i false D).dedup" in RESOLUTION.read_text(encoding="utf8")
    files = [WEIGHT, TRANSPORT, RESOLUTION, pr_file, HERE/"operations.py", HERE/"verify.py",
             Path(__file__).resolve()]
    return dict(pr_head=pr["head"], sha256={q.name: sha256(q.read_bytes()).hexdigest()
                                           for q in files})


def controls():
    rng = Random(150418)
    alphabet = tuple(product((-1,0,1), repeat=2))
    clauses = [tuple((i+1)*s for i,s in enumerate(row) if s) for row in alphabet]
    forms = [(2,tuple(c for i,c in enumerate(clauses) if mask >> i & 1))
             for mask in range(1 << len(clauses))]
    for _ in range(250):
        n = rng.randrange(1,6)
        f = tuple(tuple(rng.choice((-1,1))*rng.randrange(1,n+1)
                        for _ in range(rng.randrange(6))) for _ in range(rng.randrange(12)))
        forms.append((n, f))
    assert enxuga(((2,1),(1,2),(2,-2),(1,1))) == ((1,1),)
    assert morre(((1,2,3),(-1,2)),0)[0] == ((3,2),)
    counts = Counter()
    for n,f in forms:
        words = list(product((False,True),repeat=n))
        g = enxuga(f)
        expected = {w for w in words if sat(f,w)}
        assert expected == {w for w in words if sat(g,w)}
        for i in range(n):
            h, _, _, _ = step(g,i)
            actual = {w for w in words if sat(h,w)}
            extensions = {w[:i]+(b,)+w[i+1:] for w in expected for b in (False,True)}
            assert actual == extensions
            counts["projection_fibers"] += len(words)//2
        d = rng.choice(f) if f else ()
        ext = f + nomeia(n,d)
        for w in words:
            flags = [b for b in (False, True) if sat(ext,w+(b,))]
            assert flags == ([sat((d,),w)] if w in expected else [])
            counts["name_fibers"] += 1
        order, _ = greedy(g)
        walk = replay(f,order,n)
        assert (walk["model"] is not None) == bool(expected)
        counts["sat" if expected else "unsat"] += 1
    return dict(counts, exhaustive_two_variables=512, random=250)


def copies(f, order):
    rows = []
    for k in (1,2,3,5,8):
        g = tuple(tuple(x+(12*j if x>0 else -12*j) for x in c)
                  for j in range(k) for c in f)
        path = [i+12*j for j in range(k) for i in order]
        walk = replay(g,path,12*k)
        assert walk["peak"] == [24*k+1,72*k+16,24*k+9,72*k+69]
        assert walk["clean_clock"] == 160*k + 120*k*(k-1)
        assert walk["raw_clock"] == 224*k + 120*k*(k-1)
        assert walk["executed_pairs"] == 103*k
        rows.append(dict(k=k,steps=len(path),**{key:walk[key] for key in
                    ("peak","clean_clock","raw_clock","executed_pairs","terminal")}))
    return rows


def naming(f):
    alphabet = tuple(range(1,13))+tuple(range(-12,0))
    tests = [d for width in range(3) for d in combinations(alphabet,width)]
    counts = Counter()
    for d in tests:
        root = enxuga(f+nomeia(12,d))
        counts["names"] += 1
        counts["at_most_24"] += int(len(root) <= 24)
        counts["at_most_25"] += int(len(root) <= 25)
        stack = [root]
        while stack:
            g = stack.pop()
            assert weights(g)[1] <= 87
            assert not terminal(g)
            if g == f:
                counts["reuse_cut"] += 1
                continue
            counts["nodes"] += 1
            for i in live(g):
                h,m,v,_ = step(g,i)
                counts["probes"] += 1
                counts["pairs"] += v
                if m[1] <= 87:
                    stack.append(h)
    return dict(counts)


def receipt():
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    src = sources()
    f = instance()
    assert weights(f) == (24,72) and enxuga(f) == f
    assert all(sat(f,(b,)*12) for b in [False,True])
    first = [[i,*step(f,i)[1]] for i in live(f)]
    assert all(all(x>y for x,y in zip(row[1:],weights(f)*2)) for row in first)
    cuts = []
    limits = []
    costs = {}
    for i,key in enumerate(AXES):
        result = search(f,i)
        limit = result["score"]
        nodes = [[path, values] for score,path,values in result["cut"] if score < limit]
        probes = sum(len(values) for _,values in nodes)
        cuts.append(dict(axis=key,excluded_max=limit-1,probes=probes,nodes=nodes))
        limits.append(limit)
        costs[key] = result["costs"]
    solution = search(f,limits=limits)
    costs["joint"] = solution["costs"]
    order = solution["path"]
    plan = replay(f,order,12)
    assert plan["peak"] == limits
    quick, costs["greedy"] = greedy(f)
    data = dict(sources=src, axes=AXES, first=first, joint=plan, cuts=cuts, selection=costs,
                greedy=replay(f,quick,12), models=sum(sat(f,w) for w in product((0,1),repeat=12)))
    verify(f,data)
    for i,cut in enumerate(cuts):
        try:
            verify_cut(as_sets(f),i,limits[i],cut["nodes"][:-1])
        except AssertionError:
            continue
        raise AssertionError("incomplete cut accepted")
    data["incomplete_cuts_rejected"] = 4
    data["controls"] = controls()
    data["copies"] = copies(f,order)
    data["one_initial_name_width_at_most_2"] = naming(f)
    return data


if __name__ == "__main__":
    sys.stdout.buffer.write((json.dumps(receipt(),sort_keys=True,separators=(",",":"))+"\n").encode())
