#!/usr/bin/env python3
"""Step 1. Extract frozen-encoder embeddings.

Extract clean images for every source and external dataset.

    python scripts/extract_embeddings.py --config configs/dermatology.yaml --device cuda:1
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ccaudit.config import load_config  # noqa: E402
from ccaudit.encoders import load_encoder  # noqa: E402
from ccaudit.extract import cache_is_valid, embedding_path, extract, save_embeddings  # noqa: E402
from ccaudit.manifest import load_manifest  # noqa: E402


# Read command-line options, run the experiment and save the results.
def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--encoders", nargs="+")
    p.add_argument("--datasets", nargs="+")
    p.add_argument("--device", help="e.g. cuda:1 (pick a free GPU), cpu, auto")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--num-workers", type=int)
    p.add_argument("--force", action="store_true", help="Re-extract even if cached")
    p.add_argument("--strict", action="store_true", help="Stop at the first failing encoder")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    ex = cfg["extraction"]
    device = args.device or ex["device"]
    bs = args.batch_size or int(ex["batch_size"])
    nw = args.num_workers if args.num_workers is not None else int(ex["num_workers"])
    names = args.datasets or list(cfg["datasets"])
    manifests = {n: load_manifest(cfg, n) for n in names}

    failed = []
    for enc_name in args.encoders or cfg["encoders"]:
        jobs = []
        for name, df in manifests.items():
            path = embedding_path(cfg, enc_name, name, "clean")
            if args.force or not cache_is_valid(path, df["sample_id"]):
                jobs.append((name, df, path))
        if not jobs:
            print(f"[{enc_name}] all embeddings cached")
            continue
        print(f"[{enc_name}] {len(jobs)} files to extract on {device}")
        enc = None
        try:
            enc = load_encoder(enc_name, cfg, device, bool(ex.get("amp", True)))
            for name, df, path in jobs:
                t0 = time.time()
                X = extract(enc, df, cfg, "clean", bs, nw)
                save_embeddings(path, X, df["sample_id"], enc_name, enc.weights_id, "clean")
                print(f"  {name:>12s} clean  X={X.shape}  {time.time() - t0:.0f}s")
        except Exception as exc:  # e.g. weights that cannot be downloaded
            failed.append(enc_name)
            print(f"  FAILED {enc_name}: {exc}")
            traceback.print_exc(limit=2)
            if args.strict:
                raise
        finally:
            del enc
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
    print("[done]" + (f" failed encoders: {failed}" if failed else ""))


if __name__ == "__main__":
    main()
