#!/usr/bin/env python3
"""Step 0. Convert every dataset of a domain into the standard manifest CSV.

    python scripts/build_manifests.py --config configs/dermatology.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ccaudit import builders  # noqa: E402
from ccaudit.config import load_config  # noqa: E402
from ccaudit.manifest import manifest_path, save_manifest, summarize, validate_manifest  # noqa: E402


# Normalize an image filename for overlap checking.
def _stem(path: str) -> str:
    return Path(path).stem.replace("_downsampled", "").lower()


# Read command-line options, run the experiment and save the results.
def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--datasets", nargs="+", help="Subset of datasets to (re)build")
    p.add_argument("--no-file-check", action="store_true", help="Skip checking that every image exists")
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    names = args.datasets or list(cfg["datasets"])

    built = {}
    for name in names:
        role = "source" if name == cfg["source"] else "external"
        print(f"[build] {name} ({role}) with builder '{cfg['datasets'][name].get('builder')}'")
        df = builders.build(cfg["datasets"][name], role)
        built[name] = validate_manifest(df, name, role, check_files=not args.no_file_check)

    # The same image must not appear in two datasets (e.g. HAM10000 inside ISIC2019).
    order = [cfg["source"]] + [n for n in names if n != cfg["source"]]
    seen: dict[str, str] = {}
    for name in [n for n in order if n in built]:
        df = built[name]
        stems = df["image_path"].map(_stem)
        clash = stems.map(lambda s: s in seen)
        if clash.any():
            other = sorted({seen[s] for s in stems[clash]})
            print(f"  WARNING: {int(clash.sum())} images of {name} also appear in {other}, e.g. {list(stems[clash][:3])}")
            if name != cfg["source"] and cfg.get("drop_external_overlaps", True):
                built[name] = validate_manifest(df.loc[~clash], name, "external", check_files=False)
                print(f"  -> removed them from {name}")
        for s in built[name]["image_path"].map(_stem):
            seen.setdefault(s, name)

    for name, df in built.items():
        save_manifest(df, manifest_path(cfg, name))
        print(summarize(df, name))
    print(f"[done] manifests in {manifest_path(cfg, names[0]).parent}")


if __name__ == "__main__":
    main()
