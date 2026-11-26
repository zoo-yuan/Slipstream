"""bins-fix check: does the emulation (t7_rebuild_bins.kernel_cell_load) reproduce the KERNEL's own
cell report on an unmodified source bin? Read-only on the source. Usage: chk_kernel_true.py <bin>"""
import collections
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import data_utils.mirror_map_bin as mbin  # noqa: E402
from pufferlib.ocean.drive import binding  # noqa: E402

_spec = importlib.util.spec_from_file_location("t7_rebuild_bins", ROOT / "scripts" / "t7_rebuild_bins.py")
rebuild = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rebuild)

path = Path(sys.argv[1]).resolve()
print("mirror_map_bin:", mbin.__file__)
print("binding        :", binding.__file__)
d = mbin.read_bin(path)
roads = d["roads"]
types = collections.Counter(int(r["type"]) for r in roads)
lanes = [r for r in roads if rebuild._is_lane(r["type"])]
print(f"bin={path.name} bytes={path.stat().st_size}")
print(f"flags: phase={d['has_phase_section']} width={d['has_width_section']} zone={d['has_zone_section']} "
      f"graph_n={d['lane_graph']['n']} traffic={len(d['traffic'])} agents={len(d['agents'])} objects={len(d['objects'])}")
print(f"road elements={len(roads)}  drive lanes(type 0..9)={len(lanes)}  type==2: {sum(1 for r in roads if r['type'] == 2)}/{len(roads)}")
print("types:", dict(sorted(types.items())))
print(f"posted limit lanes: {sum(1 for r in lanes if r['speed_limit'] > 0)}/{len(lanes)}")
load = rebuild.kernel_cell_load(roads)
over = sorted(((c, n) for c, n in load.items() if n > rebuild.MAX_ENTITIES_PER_CELL), key=lambda kv: (-kv[1], kv[0]))
print(f"emulation: total grid entities={sum(load.values())} "
      f"cells={len(load)} max_cell={max(load.values(), default=0)} over_cap_cells={len(over)}")
print("emulation over-cap (cell -> entities):", over[:20])
g = rebuild.gate_preload(path)
print("KERNEL preload on the SOURCE:", {k: g[k] for k in ("passed", "cached", "seconds", "error")})
print("KERNEL stderr:", (g["kernel_stderr"] or "").strip()[-600:])
