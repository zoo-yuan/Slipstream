#!/usr/bin/env python3
"""t9_val255_coverage.py — 权威检查：官方 255 token 在 farm/extracted 两个 db 源的覆盖率。

用法（lab42）：$PY scripts/t9_val255_coverage.py --tokens <tokens_vegas.txt> \
    --farm <val_db_farm> --extracted <extracted val dir> --out <json>
tokens 文件是单行逗号分隔（val14 惯例）。逐 db 打开 sqlite scenario 表建 token->log 映射，
malformed db 记名跳过。输出：每 token 的 log、两个源各自的覆盖数、可用 db 列表。
"""
import argparse
import glob
import json
import sqlite3
import sys
import time
from pathlib import Path


def load_tokens(path: str) -> list:
    text = Path(path).read_text().strip()
    return [t for chunk in text.replace("\n", ",").split(",") for t in chunk.strip().split() if t.strip()]


def scan_dbs(dbs, tokens_needed, label):
    """nuPlan db 模式（scene 表：token BLOB + log_token BLOB；log 表：token→logfile）。
    token 十六进制串 = scene.token 的 hex。malformed db 记名跳过。"""
    need = set(tokens_needed)
    found = {}
    bad = []
    t0 = time.time()
    for i, db in enumerate(dbs):
        try:
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=10)
            logmap = {
                t.hex(): (name or "")
                for t, name in con.execute("SELECT token, logfile FROM log").fetchall()
            }
            rows = con.execute(
                "SELECT lower(hex(s.token)), lower(hex(s.log_token)) FROM scene s"
            ).fetchall()
            con.close()
        except Exception:  # malformed db
            bad.append(str(db))
            continue
        db_stem = Path(db).name.replace(".db", "")
        for tok, log_tok in rows:
            if tok in need:
                found[tok] = logmap.get(log_tok) or db_stem
        if (i + 1) % 200 == 0:
            print(f"[{label}] {i+1}/{len(dbs)} dbs, matched {len(found)}/{len(need)} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    return found, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--farm", required=True)
    ap.add_argument("--extracted", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tokens = load_tokens(args.tokens)
    print(f"tokens: {len(tokens)}")

    farm_dbs = sorted(glob.glob(str(Path(args.farm) / "*.db")))
    print(f"farm dbs: {len(farm_dbs)}")
    farm_map, farm_bad = scan_dbs(farm_dbs, tokens, "farm")

    ext_map, ext_bad = {}, []
    if args.extracted:
        ext_dbs = sorted(glob.glob(str(Path(args.extracted) / "*.db")))
        print(f"extracted dbs: {len(ext_dbs)}")
        ext_map, ext_bad = scan_dbs(ext_dbs, tokens, "ext")

    union = dict(farm_map)
    union.update({k: v for k, v in ext_map.items() if k not in union})
    missing = [t for t in tokens if t not in union]

    out = {
        "n_tokens": len(tokens),
        "farm": {"n_dbs": len(farm_dbs), "matched": len(farm_map), "malformed": farm_bad},
        "extracted": {"n_dbs": len(ext_dbs) if args.extracted else 0,
                      "matched": len(ext_map), "malformed": ext_bad},
        "union_matched": len(union),
        "missing_tokens": missing,
        "token_to_log": union,
        "distinct_logs": sorted(set(union.values())),
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"union matched {len(union)}/{len(tokens)}; missing {len(missing)}")
    print(f"distinct logs covered: {len(out['distinct_logs'])}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
