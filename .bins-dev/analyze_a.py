import sys, collections, math
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data_utils.mirror_map_bin as m

F32 = np.float32
CELL = F32(5.0)

def kernel_cell_load(roads):
    """Kernel-true float32 emulation of map_data.h init_grid_map cell counting."""
    cand = [r for r in roads if (0 <= r["type"] <= 9) or (20 <= r["type"] <= 29)]
    xs = [np.asarray(r["x"], dtype=np.float32) for r in cand]
    ys = [np.asarray(r["y"], dtype=np.float32) for r in cand]
    allx = np.concatenate(xs); ally = np.concatenate(ys)
    tlx, tly = allx.min(), ally.max()
    brx, bry = allx.max(), ally.min()
    gw = F32(brx - tlx); gh = F32(tly - bry)
    cols = int(F32(gw / CELL)) + 1; rows = int(F32(gh / CELL)) + 1
    flat = {}
    for r, x, y in zip(cand, xs, ys):
        xc = F32(F32(x[:-1] + x[1:]) / F32(2.0))
        yc = F32(F32(y[:-1] + y[1:]) / F32(2.0))
        gx = (F32(xc - tlx) / CELL).astype(np.int64)
        gy = (F32(yc - bry) / CELL).astype(np.int64)
        gi = gy * cols + gx
        for k, n in zip(*np.unique(gi, return_counts=True)):
            flat[int(k)] = flat.get(int(k), 0) + int(n)
    return flat, (int(tlx*1e3)/1e3, int(tly*1e3)/1e3, int(brx*1e3)/1e3, int(bry*1e3)/1e3), cols, rows

def naive_cell_load(roads, cell=5.0):
    load = {}
    for e in roads:
        if not ((0 <= e["type"] <= 9) or (20 <= e["type"] <= 29)):
            continue
        xy = np.asarray(list(zip(e["x"], e["y"])), dtype=np.float64)
        mid = (xy[:-1] + xy[1:]) / 2.0
        cs = np.floor(mid / cell).astype(int)
        for cx, cy in zip(cs[:, 0], cs[:, 1]):
            load[(int(cx), int(cy))] = load.get((int(cx), int(cy)), 0) + 1
    return load

for p in sys.argv[1:]:
    d = m.read_bin(Path(p))
    roads = d["roads"]
    types = collections.Counter(r["type"] for r in roads)
    k, ext, cols, rows = kernel_cell_load(roads)
    n = naive_cell_load(roads)
    over_k = {c: v for c, v in k.items() if v > 64}
    over_n = {c: v for c, v in n.items() if v > 64}
    lanes = [r for r in roads if 0 <= r["type"] <= 9]
    lim = collections.Counter(round(r["speed_limit"], 2) for r in lanes)
    print(Path(p).name, "roads", len(roads), dict(sorted(types.items())), "lanes", len(lanes), "has_zone", d["has_zone_section"], "has_width", d["has_width_section"], "has_phase", d["has_phase_section"], "graph_n", d["lane_graph"]["n"], "traffic", len(d["traffic"]))
    print("   kernel-true: cols×rows", cols, rows, "extent", ext, "max cell", max(k.values()), "cells>64:", len(over_k), "cells>56:", sum(1 for v in k.values() if v > 56), "cells>48:", sum(1 for v in k.values() if v > 48), "total entities", sum(k.values()))
    if over_k: print("   over-cap cells (kernel idx -> count):", dict(sorted(over_k.items(), key=lambda kv: -kv[1])[:12]))
    print("   naive(abs floor) : max cell", max(n.values()), "cells>64:", len(over_n), dict(sorted(over_n.items(), key=lambda kv: -kv[1])[:6]))
    print("   speed limits:", dict(sorted(lim.items())), "zone idx:", collections.Counter(r["speed_zone_idx"] for r in lanes))
