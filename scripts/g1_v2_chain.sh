#!/bin/bash
# G1 v2 route 验证链：CPU 评测（GPU 故障期）+ route 折返审计。重启安全（无 /tmp 依赖）。
set -u
PD=/home/zoo/rino_we/808-Scale-AD/Slipstream
cd $PD
export G1_CPU=1 G1_ACTION_SELECT=mode
rm -rf artifacts/g1/eval/E3v2
.venv/bin/python scripts/g1_eval.py --scenarios artifacts/g1/scenarios_v2 \
  --models E3v2=$PD/artifacts/t5-E3_lane_progv1-4x/ckpt/E3_lane_progv1 \
  --out artifacts/g1/g1_results_v2.json --run-evals > artifacts/g1/v2_eval.log 2>&1
PYTHONPATH=$PD .venv/bin/python - > artifacts/g1/v2_route_audit.txt 2>&1 <<'EOF'
import numpy as np
from pufferlib.viz import read_replay_zlib
from pathlib import Path
bad = 0
for z in sorted(Path("artifacts/g1/eval/E3v2").glob("**/*.replay.zlib")):
    H, ch = read_replay_zlib(str(z))
    r = np.asarray(ch["route_f32"]).reshape(-1, 2)
    if len(r) < 2: continue
    seg = np.diff(r, axis=0)
    d = np.abs(np.diff(np.unwrap(np.arctan2(seg[:, 1], seg[:, 0]))))
    L = np.hypot(seg[:, 0], seg[:, 1])
    rev = int((d > 2.5).sum())
    print(f"{z.stem[:44]}: pts={len(r)} total={L.sum():.0f}m net={np.hypot(*(r[-1]-r[0])):.0f}m reversals={rev}")
    bad += rev
print("TOTAL_REVERSALS:", bad)
EOF
tail -2 artifacts/g1/v2_eval.log
echo V2_CHAIN_DONE
