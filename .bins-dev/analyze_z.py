"""Hypothesis test: is a CARLA zone == (one road) == endpoint-grouping of same-limit lanes?"""
import sys, glob, math, collections
import numpy as np
from pathlib import Path

def groups_by_endpoint(lanes, R, len_tol):
    n = len(lanes)
    s = np.array([[r["x"][0], r["y"][0]] for r in lanes]); e = np.array([[r["x"][-1], r["y"][-1]] for r in lanes])
    L = np.array([r["length"] for r in lanes]); lim = np.array([round(r["speed_limit"], 3) for r in lanes])
    dss = np.hypot(*(s[:, None, :] - s[None, :, :]).T); dee = np.hypot(*(e[:, None, :] - e[None, :, :]).T)
    dse = np.hypot(*(s[:, None, :] - e[None, :, :]).T); des = dse.T
    same = (dss <= R) & (dee <= R); opp = (dse <= R) & (des <= R)
    ok = (same | opp) & (np.abs(L[:, None] - L[None, :]) <= len_tol * np.maximum(L[:, None], L[None, :]) + 10.0) & (lim[:, None] == lim[None, :])
    parent = list(range(n))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for i in range(n):
        for j in np.nonzero(ok[i])[0]:
            a, b = find(i), find(j)
            if a != b: parent[a] = b
    g = {}
    out = []
    for i in range(n):
        r = find(i)
        if r not in g: g[r] = len(g)
        out.append(g[r])
    return np.array(out)

def ari(a, b):
    ct = collections.Counter(zip(a, b))
    n = len(a)
    def comb2(x): return x * (x - 1) / 2
    sum_ij = sum(comb2(v) for v in ct.values())
    sum_a = sum(comb2(v) for v in collections.Counter(a).values())
    sum_b = sum(comb2(v) for v in collections.Counter(b).values())
    exp = sum_a * sum_b / comb2(n)
    mx = 0.5 * (sum_a + sum_b)
    return (sum_ij - exp) / (mx - exp) if mx != exp else 1.0

def diag(rs):
    xs = [x for r in rs for x in r["x"]]; ys = [y for r in rs for y in r["y"]]
    return math.hypot(max(xs) - min(xs), max(ys) - min(ys))

def describe(label, groups, lanes):
    per = collections.defaultdict(list)
    for g, r in zip(groups, lanes): per[g].append(r)
    sizes = [len(v) for v in per.values()]
    dg = [diag(v) for v in per.values()]
    tl = [sum(r["length"] for r in v) for v in per.values()]
    print(f"   {label}: zones={len(sizes)} lanes/zone mean={np.mean(sizes):.1f} median={np.median(sizes):.0f} max={max(sizes)} | bbox diag med={np.median(dg):.0f} p90={np.percentile(dg,90):.0f} max={max(dg):.0f} | lane-len/zone med={np.median(tl):.0f}")

for R in (15.0, 30.0, 50.0):
    print(f"R={R}")
    for p in sorted(glob.glob("pufferlib/resources/drive/binaries/carla/*.bin")):
        sys.path.insert(0, "data_utils")
        import mirror_map_bin as m
        d = m.read_bin(Path(p))
        lanes = [r for r in d["roads"] if 0 <= r["type"] <= 9]
        zl = [r for r in lanes if r["speed_zone_idx"] >= 0]
        truth = np.array([r["speed_zone_idx"] for r in zl])
        pred = groups_by_endpoint(zl, R, 0.5)
        # exact-match: truth zone -> set of lanes equals a predicted group?
        tsets = {z: set(i for i, t in enumerate(truth) if t == z) for z in set(truth)}
        psets = collections.defaultdict(set)
        for i, g in enumerate(pred): psets[g].add(i)
        exact = sum(1 for z, s in tsets.items() if s in psets.values())
        if R == 30.0:
            describe("CARLA truth   ", truth, zl)
            describe("endpoint-group", pred, zl)
        print(f"   {Path(p).name}: truth zones={len(tsets)} pred groups={len(psets)} exact={exact}/{len(tsets)} ARI={ari(truth, pred):.3f}")
