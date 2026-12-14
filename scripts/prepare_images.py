#!/usr/bin/env python3
"""Step -1 (retina, mammography). Write the prepared images once, before building the manifests.

For every dataset in the config that has `prep` (fundus | dicom) and `prepared_dir`, the dataset's
builder lists its images with their ORIGINAL paths; each image is prepared (see ccaudit/prepare.py)
and saved as <prepared_dir>/<sample_id>.png. Finished files are skipped, so the script can be
stopped and restarted. An index (<prepared_dir>/_prepared_index.csv) records every file.

  python scripts/prepare_images.py --config configs/retina.yaml --workers 16
  python scripts/prepare_images.py --config configs/mammography.yaml --workers 16
Then: python scripts/build_manifests.py --config configs/<domain>.yaml
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ccaudit import builders  # noqa: E402
from ccaudit.config import load_config  # noqa: E402
from ccaudit.prepare import DEFAULT_SIZE, PREPARERS, prepared_path  # noqa: E402


# Prepare one image and report success or failure.
def _job(args):
    kind, src, dst, size = args
    try:
        info = PREPARERS[kind](src, dst, size)
        return {"ok": True, **info}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


# Read command-line options, run the experiment and save the results.
def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", required=True)
    p.add_argument("--datasets", nargs="+")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--force", action="store_true", help="Rewrite files that already exist")
    args = p.parse_args()
    cfg = load_config(args.config)

    for name in args.datasets or list(cfg["datasets"]):
        dcfg = copy.deepcopy(cfg["datasets"][name])
        kind = dcfg.get("prep")
        if not kind:
            print(f"[{name}] no 'prep' in the config: nothing to prepare")
            continue
        size = int(dcfg.get("prepared_size", DEFAULT_SIZE))
        out_dir = Path(dcfg["prepared_dir"]).expanduser()
        out_dir.mkdir(parents=True, exist_ok=True)
        dcfg["use_prepared"] = False                      # the builder returns the original paths
        role = "source" if name == cfg["source"] else "external"
        print(f"[{name}] listing images with builder '{dcfg['builder']}' ...")
        df = builders.build(dcfg, role)
        todo = []
        for sid, src in zip(df["sample_id"], df["image_path"]):
            dst = prepared_path(dcfg, sid)
            if args.force or not dst.is_file():
                todo.append((sid, (kind, src, str(dst), size)))
        print(f"[{name}] {len(df)} images, {len(df) - len(todo)} already prepared, {len(todo)} to do ({kind}, {size}px)")
        results, t0 = {}, time.time()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for k, ((sid, job), res) in enumerate(zip(todo, pool.map(_job, [j for _, j in todo], chunksize=8))):
                results[sid] = res
                if (k + 1) % 500 == 0:
                    print(f"    {k + 1}/{len(todo)} done ({time.time() - t0:.0f}s)")
        failed = {s: r["error"] for s, r in results.items() if not r["ok"]}
        index_file = out_dir / "_prepared_index.csv"
        old = pd.read_csv(index_file, dtype=str) if index_file.is_file() else pd.DataFrame()
        new = pd.DataFrame([{"sample_id": s, "original": j[1], "prepared": j[2], **results[s]}
                            for s, j in todo if s in results and results[s]["ok"]])
        if len(new):
            merged = pd.concat([old[~old["sample_id"].isin(new["sample_id"])] if len(old) else old, new.astype(str)])
            merged.to_csv(index_file, index=False)
        print(f"[{name}] prepared {len(new)} in {time.time() - t0:.0f}s; failed {len(failed)}")
        for s, e in list(failed.items())[:10]:
            print(f"    FAILED {s}: {e}")
    print("[done] now run: python scripts/build_manifests.py --config", args.config)


if __name__ == "__main__":
    main()
