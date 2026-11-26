"""CARLA zone hypothesis: zone == connected component of DIRECT lane<->lane links (no junction hops), same limit."""
import sys, glob, math, collections
import numpy as np
from pathlib import Path
sys.path.insert(0, "data_utils"); import mirror_map_bin as m

def comp_direct_link(lanes):
    n = len(lanes); idx = {r["id"]: i for i, r in enumerate(lanes)}
    parent = list(range(n))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    lim = [round(r["speed_limit"], 3) for r in lanes]
    for i, r in enumerate(lanes):
        for e in r["exit_lanes"]:
            j = idx.get(e)
            if j is None or lim[i] != lim[j]: continue
            a, b = find(i), find(j)
            if a != b: parent[a] = b
    g = {}; out = []
    for i in range(n):
        r = find(i)
        if r not in g: g[r] = len(g)
        out.append(g[r])
    return np.array(out)

def comp_all_links(lanes):
    """components over ALL exit links (junction connectors transparent), then split zoned lanes by limit"""
    n = len(lanes); idx = {r["id"]: i for i, r in enumerate(lanes)}
    parent = list(range(n))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for i, r in enumerate(lanes):
        for e in r["exit_lanes"]:
            j = idx.get(e)
            if j is None: continue
            a, b = find(i), find(j)
            if a != b: parent[a] = b
    g = {}; out = []
    for i in range(n):
        r = lanes[i]
        key = (find(i), round(r["speed_limit"], 3)) if r["speed_zone_idx"] >= 0 else None
        if key is None:
            out.append(-1); continue
        if key not in g: g[key] = len(g)
        out.append(g[key])
    return np.array([v for v in out if v >= 0])

def ari(a, b):
    ct = collections.Counter(zip(a, b)); n = len(a)
    c2 = lambda x: x * (x - 1) / 2
    si = sum(c2(v) for v in ct.values()); sa = sum(c2(v) for v in collections.Counter(a).values()); sb = sum(c2(v) for v in collections.Counter(b).values())
    exp = sa * sb / c2(n); mx = 0.5 * (sa + sb)
    return (si - exp) / (mx - exp) if mx != exp else 1.0

allL = []
for p in sorted(glob.glob("pufferlib/resources/drive/binaries/carla/*.bin")):
    d = m.read_bin(Path(p)); lanes = [r for r in d["roads"] if 0 <= r["type"] <= 9]
    zl = [r for r in lanes if r["speed_zone_idx"] >= 0]
    truth = np.array([r["speed_zone_idx"] for r in zl]); pred_all = comp_all_links(lanes); pred = comp_direct_link(zl)
    tsets = {z: frozenset(i for i, t in enumerate(truth) if t == z) for z in set(truth)}
    psets = set(frozenset(np.nonzero(pred == g)[0]) for g in set(pred))
    exact = sum(1 for s in tsets.values() if s in psets)
    L = [r["length"] for r in zl]; allL += L
    tl = np.array([r["speed_limit"] for r in zl]); same_lim = all(len(set(tl[truth == z])) == 1 for z in set(truth))
    psets2 = set(frozenset(np.nonzero(pred_all == g)[0]) for g in set(pred_all)); exact2 = sum(1 for s_ in tsets.values() if s_ in psets2)
    print(f"{Path(p).name}: truth zones={len(tsets)} (single-limit each: {same_lim}) | direct-link comps={len(psets)} exact={exact} ARI={ari(truth, pred):.3f} | all-link comps={len(psets2)} exact={exact2}/{len(tsets)} ARI={ari(truth, pred_all):.3f} | lane len med={np.median(L):.0f} p90={np.percentile(L,90):.0f}")
print("CARLA lane length (zoned lanes, n=%d): median=%.0f mean=%.0f p90=%.0f" % (len(allL), np.median(allL), np.mean(allL), np.percentile(allL, 90)))
for p in sorted(glob.glob(sys.argv[1] + "/*.bin")):
    d = m.read_bin(Path(p)); lanes = [r for r in d["roads"] if 0 <= r["type"] <= 9]
    L = np.array([r["length"] for r in lanes]); lim = np.array([r["speed_limit"] for r in lanes])
    ll = comp_direct_link(lanes) if len(lanes) else []
    print(f"{Path(p).name}: lanes n={len(L)} len median={np.median(L):.0f} mean={np.mean(L):.0f} p10={np.percentile(L,10):.0f} p90={np.percentile(L,90):.0f} max={L.max():.0f} m | direct-link same-limit comps={len(set(ll))} | limits>0: {(lim>0).sum()}/{len(lim)}")
    # how many lanes have direct lane-lane links?
    ids = {r["id"] for r in lanes}; nl = sum(1 for r in lanes for e in r["exit_lanes"] if e in ids)
    print(f"    direct lane->lane exit links: {nl}; lanes with exits: {sum(1 for r in lanes if r['exit_lanes'])}; lanes with entries: {sum(1 for r in lanes if r['entry_lanes'])}")
