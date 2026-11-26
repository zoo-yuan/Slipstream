"""val14 drivable-area disagreement audit: nuPlan metric vs kernel offroad flag (our bin) on the same scenarios.

Preliminary (2026-11-27 02:20). Column semantics follow scripts/g1_metrics.py / the G1 verifier's usage:
metrics_f32 row 0 (ego) col 1 = kernel offroad flag, col 0 = kernel collision metric; val14 obs replays exist
only for failing scenarios (COSIM_OBS_HTML=failures, score<0.9), so the compliant group is a biased subsample.
Result on lab42 (L1_vegas: nuPlan DA=0 n=142, 92 with zero kernel-offroad frames; E5_vegas: kernel-offroad in
56-65% of frames even when nuPlan says compliant): the kernel's on-road region (our city bins) and nuPlan's
drivable area disagree in BOTH directions -> training against the bin's offroad penalty does not optimise the
val14 metric. Root cause (corner-vs-centre test, lane-width fallback, sparsification) needs its own audit.
Usage (lab42, CPU): python scripts/t7_val14_da_audit.py <val14 label dir with per_scenario.csv + shard_*/obs_html>
"""
import glob, os, sys, csv, json
import numpy as np
sys.path.insert(0, "/home/zoo/rino_we/808-Scale-AD/Slipstream")
from pufferlib.viz import read_replay_zlib
B = sys.argv[1]  # e.g. .../val14/L1_vegas
per = {r["scenario"]: r for r in csv.DictReader(open(f"{B}/per_scenario.csv"))}
zs = {}
for z in glob.glob(f"{B}/shard_*/obs_html/*.replay.zlib"):
    zs[os.path.basename(z).split(".")[0]] = z
print("scenarios in table:", len(per), "| obs replays available:", len(zs))
rows = []
for tok, z in sorted(zs.items()):
    r = per.get(tok)
    if r is None: continue
    try:
        H, ch = read_replay_zlib(z, chunk_names={"agent_f32", "agent_i32", "metrics_f32"})
        a = np.asarray(ch["agent_f32"]); m = np.asarray(ch["metrics_f32"]); i = np.asarray(ch["agent_i32"])
        T = min(a.shape[0], m.shape[0])
        off = m[:T, 0, 1] > 0            # kernel offroad flag, ego row 0 (M_OFFROAD=1 per g1_metrics)
        col = m[:T, 0, 0] > 0
        valid = i[:T, 0, 2] == 1
        lat = None
        rows.append((tok, float(r["drivable_area_compliance"]), float(r["no_ego_at_fault_collisions"]), float(r["ego_progress_along_expert_route"]), int((off & valid).sum()), int(valid.sum()), int((col & valid).sum())))
    except Exception as e:
        rows.append((tok, float(r["drivable_area_compliance"]), -1, -1, -1, -1, str(e)[:40]))
da0 = [x for x in rows if x[1] == 0.0]; da1 = [x for x in rows if x[1] == 1.0]
def summ(xs, tag):
    if not xs: print(tag, "none"); return
    koff = [x[4] for x in xs if isinstance(x[4], int)]; frames = [x[5] for x in xs if isinstance(x[5], int)]
    print("%s n=%d | kernel-offroad frames: scenarios with >0 kernel-offroad frames = %d/%d | total kernel-offroad frames %d over %d ego frames (%.2f%%)" % (
        tag, len(xs), sum(1 for k in koff if k > 0), len(koff), sum(koff), sum(frames), 100.0 * sum(koff) / max(1, sum(frames))))
summ(da0, "nuPlan drivable_area_compliance == 0")
summ(da1, "nuPlan drivable_area_compliance == 1")
print("per-scenario (tok[:8], nuDA, nuNoColl, nuProg, kernelOffroadFrames, egoFrames, kernelCollisionFrames):")
for x in sorted(rows, key=lambda x: (x[1], x[0]))[:40]:
    print("  ", x[0][:8], x[1], x[2], round(x[3], 3), x[4], x[5], x[6])
