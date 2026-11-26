"""v5 route fix: post-process existing G1 scenario bins.

The route's lane indices (v1 matcher output) stay -- road count/types/widths
symmetry untouched -- but each route lane's polyline is REPLACED by an equal
slice of the ego's own future trajectory (evenly split by arc length). The
route polyline therefore equals the expert path: monotone, zero zig-zag, and
it keeps the bin's Python-write / C-read symmetry intact (S>0 lanes keep
widths arrays of matching length).

Usage:
  python scripts/g1_route_v5.py --in artifacts/g1/scenarios --out artifacts/g1/scenarios_v5
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data_utils.mirror_map_bin as mbin

FALLBACK_W = 3.5


def ego_future(bin_data):
    ego = bin_data["agents"][0]
    if "cols" in ego:  # mirror_map_bin read side
        c = ego["cols"]
        return np.asarray(c["x"], dtype=np.float64), np.asarray(c["y"], dtype=np.float64), ego["T"]
    raw = np.frombuffer(ego["raw"], dtype=np.float32)
    T = ego["T"]
    a = raw.reshape(10, T)
    return a[0].astype(np.float64), a[1].astype(np.float64), T


def resample_by_arclength(xy, n_seg):
    """n_seg+1 points, evenly spaced by arc length."""
    d = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
    cum = np.concatenate([[0.0], np.cumsum(d)])
    total = cum[-1]
    if total < 1e-6:
        return xy
    want = np.linspace(0.0, total, n_seg + 1)
    x = np.interp(want, cum, xy[:, 0])
    y = np.interp(want, cum, xy[:, 1])
    return np.stack([x, y], axis=1)


def fix_bin(src: Path, dst: Path):
    d = mbin.read_bin(src)
    route = [int(r) for r in d["agents"][0].get("route", [])]
    ex, ey, T = ego_future(d)
    ego_xy = np.stack([ex, ey], axis=1)
    if len(route) == 0 or len(ego_xy) < 2:
        return 0, 0
    # split ego arc over the route lanes in order
    fixed = 0
    for k, ri in enumerate(route):
        road = None
        for r in d["roads"]:
            if int(r.get("id", -1)) == ri:
                road = r
                break
        if road is None:
            continue
        old_n = len(road.get("x", ()))
        if old_n == 0:
            continue
        seg = resample_by_arclength(ego_xy, max(2, old_n))
        # this lane covers its share: use ego slice proportional to k/len(route)
        lo, hi = k / len(route), (k + 1) / len(route)
        d_arc = np.hypot(np.diff(ego_xy[:, 0]), np.diff(ego_xy[:, 1]))
        cum = np.concatenate([[0.0], np.cumsum(d_arc)])
        total = cum[-1]
        i0 = int(np.searchsorted(cum, total * lo))
        i1 = max(i0 + 2, int(np.searchsorted(cum, total * hi)))
        slice_xy = ego_xy[i0:i1]
        seg = resample_by_arclength(slice_xy, old_n - 1)  # EXACT same point count
        n_new = len(seg)
        assert n_new == old_n, (n_new, old_n)
        road["x"] = tuple(seg[:, 0].astype(np.float64).tolist())
        road["y"] = tuple(seg[:, 1].astype(np.float64).tolist())
        # S / z / headings / widths / entry_lanes / exit_lanes untouched -- the
        # C reader's structural assumptions all hold; only geometry moves.
        fixed += 1
    mbin.write_bin(d, dst)
    return fixed, len(route)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for p in sorted(Path(args.inp).glob("*.bin")):
        fixed, total = fix_bin(p, out / p.name)
        print(f"{p.stem[:48]}: route lanes fixed {fixed}/{total}")
    print("V5_DONE")


if __name__ == "__main__":
    main()
