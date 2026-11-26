import sys, collections, math
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data_utils.mirror_map_bin as m
F32 = np.float32; CELL = F32(5.0)
d = m.read_bin(Path(sys.argv[1]))
roads = d["roads"]
cand = [r for r in roads if (0 <= r["type"] <= 9) or (20 <= r["type"] <= 29)]
xs = [np.asarray(r["x"], dtype=np.float32) for r in cand]; ys = [np.asarray(r["y"], dtype=np.float32) for r in cand]
allx = np.concatenate(xs); ally = np.concatenate(ys)
tlx, tly, brx, bry = allx.min(), ally.max(), allx.max(), ally.min()
cols = int(F32(F32(brx - tlx) / CELL)) + 1; rows = int(F32(F32(tly - bry) / CELL)) + 1
per = collections.defaultdict(list)
for r, x, y in zip(cand, xs, ys):
    xc = F32(F32(x[:-1] + x[1:]) / F32(2.0)); yc = F32(F32(y[:-1] + y[1:]) / F32(2.0))
    gx = (F32(xc - tlx) / CELL).astype(np.int64); gy = (F32(yc - bry) / CELL).astype(np.int64)
    for k in gy * cols + gx:
        per[int(k)].append(r["id"])
hot = sorted(((k, v) for k, v in per.items() if len(v) > 64), key=lambda kv: -len(kv[1]))
print("cols", cols, "rows", rows)
for k, ids in hot:
    cy, cx = divmod(k, cols)
    print(f"cell {k}: (col {cx}, row {cy}) x∈[{tlx+cx*5:.1f},{tlx+(cx+1)*5:.1f}] y∈[{bry+cy*5:.1f},{bry+(cy+1)*5:.1f}] entities={len(ids)}")
    comp = collections.Counter()
    segs = collections.Counter()
    lens = []
    for i in ids:
        r = roads[i]
        kind = "lane" if r["type"] <= 9 else f"type{r['type']}"
        comp[kind] += 1; segs[kind] += ids.count(i)
        if r["type"] <= 9:
            ln = float(r.get("length", 0.0))
        else:
            xy = np.asarray(list(zip(r["x"], r["y"])), dtype=np.float64)
            ln = float(np.hypot(*np.diff(xy, axis=0).T).sum()) if len(xy) > 1 else 0.0
        lens.append(ln)
    print("   distinct entities:", len(set(ids)), dict(comp), " segments:", dict(segs), " median entity len %.1f m" % float(np.median(lens)))
# neighbours of hot cells
for k, ids in hot:
    cy, cx = divmod(k, cols)
    nb = {k2: len(v) for k2, v in per.items() if abs(k2 % cols - cx) <= 1 and abs(k2 // cols - cy) <= 1}
    print("hot", k, "neighbourhood loads:", dict(sorted(nb.items())))
