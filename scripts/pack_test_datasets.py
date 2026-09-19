#!/usr/bin/env python
"""Pack all test datasets (per-Cn2 and all_cn2) for evaluation at 50px."""

from __future__ import annotations

import sys
from pathlib import Path

from csc.configs.loader import load_module
from csc.data.manifest import DatasetManifest
from csc.data.memmap import MemmapPack, pack_dataset, pack_directory
from csc.data.registry import resolve_dataset


def main():
  manifest_path = Path("data/v2/study/manifest.json")
  manifest = DatasetManifest.load(manifest_path)
  pack_root = Path("data/packs/pairs")
  resolution = 50

  study_mod = load_module("configs/data/study500.py")
  per_cn2 = list(study_mod.PER_CN2_TEST)
  all_datasets = per_cn2 + ["lg15/res500_bin1/test/all_cn2", "study500/test/all_cn2"]

  print(f"Packing {len(all_datasets)} test datasets into {pack_root} at {resolution}px...")

  for ds_name in all_datasets:
    out_dir = pack_directory(pack_root, resolution, ds_name)
    header_file = out_dir / "header.json"
    data_file = out_dir / "data.npy"
    if header_file.is_file() and data_file.is_file():
      try:
        pack = MemmapPack(out_dir)
        if pack.header.resolution == resolution and pack.header.dataset == ds_name:
          print(f"[EXISTS] {ds_name} -> {out_dir} ({len(pack)} samples)")
          continue
      except Exception:
        pass

    shards = resolve_dataset(ds_name, manifest)
    print(f"[PACKING] {ds_name} ({len(shards)} shards) -> {out_dir}...")
    pack_dataset(
      shards,
      manifest.root,
      str(out_dir),
      observable="intensity",
      dtype="float16",
      resolution=resolution,
      workers=4,
      dataset=ds_name,
    )
    pack = MemmapPack(out_dir)
    print(f"[DONE] {ds_name}: {len(pack)} samples, shape={pack.array.shape}")

  print("All test datasets successfully packed!")


if __name__ == "__main__":
  main()

