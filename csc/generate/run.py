"""Generating a shard.

The loop is deliberately dull: for every realization and every class, derive the medium seed,
propagate the symbol and its pilots through that medium, store the result.  All the care is in the
pieces it calls -- one medium per sample, one volume per solve, pilots sharing the symbol's medium.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from csc.generate.config import GenerateConfig
from csc.generate.seeds import sample_seed, seed_block
from csc.generate.simulate import Propagator, SampleFields, transmit_coefficients
from csc.generate.writer import ShardWriter

__all__ = ["SPLITS", "generate_shard", "plan_shards"]

#: The order splits are laid out in the seed space.
SPLITS = ("train", "val", "test")


def plan_shards(counts: dict[str, int], cn2_grid, num_classes: int) -> list[dict]:
  """Assign every ``(split, Cn2)`` shard a disjoint seed block.

  Doing the whole layout in one place is what makes the disjointness obvious: the blocks are
  numbered consecutively over the full product, so no two shards can collide by construction,
  and a shell script only has to ask for the shard it wants.

  Args:
    counts: realizations per split; a split absent or zero is skipped.
    cn2_grid: the turbulence levels to generate, one shard each per split.
    num_classes: symbols per realization, which sets a block's length.

  Returns:
    One dict per shard, with its split, ``cn2``, realization count, seed block and index.
  """
  plan = []
  index = 0
  start = 0
  for split in SPLITS:
    n = counts.get(split, 0)
    if not n:
      continue
    for cn2 in cn2_grid:
      block = seed_block(start, n, num_classes)
      plan.append(
        {
          "split": split,
          "cn2": cn2,
          "n_realizations": n,
          "seeds": block,
          "shard_index": index,
        }
      )
      start = block.stop
      index += 1
  return plan


def generate_shard(
  path: str | Path,
  config: GenerateConfig,
  *,
  split: str,
  cn2: float,
  n_realizations: int,
  seed_start: int,
  progress: Callable[[int, int], None] | None = None,
  compression: str | None = None,
  copy_symbol_from: str | Path | None = None,
) -> Path:
  """Generate and write one ``(split, cn2)`` shard.

  Args:
    path: destination file; parent directories are created.
    config: the grid, beam, medium and alphabet to generate with.
    split: which split this shard belongs to.
    cn2: turbulence structure constant for every sample in it.
    n_realizations: independent media; each carries one sample per symbol.
    seed_start: first seed of this shard's block, from :func:`plan_shards`.
    progress: called as ``(done, total)`` after every sample.
    compression: HDF5 filter for the field arrays.  ``None`` -- the default -- is two orders of
      magnitude faster and costs 7% of the space, because speckle barely compresses.

  Returns:
    The path written.
  """
  # The alphabet decides what is transmitted for each label.  For the default subset code this
  # is the bit pattern; for a dictionary it is that entry's coefficient vector, which may carry
  # amplitudes and phases the bit table cannot express.
  alphabet = config.symbols
  num_classes = alphabet.num_classes

  propagator = Propagator(config)
  total = n_realizations * num_classes
  done = 0

  ref_symbols = ref_seeds = ref_coeffs = None
  if copy_symbol_from is not None:
    import h5py

    with h5py.File(copy_symbol_from, "r") as ref_f:
      ref_symbols = ref_f["psi_symbol"][:]
      ref_seeds = ref_f["seeds"][:]
      ref_coeffs = ref_f["coeffs"][:]
    if ref_symbols.shape[:2] != (n_realizations, num_classes):
      raise ValueError(
        f"copy_symbol_from shape {ref_symbols.shape[:2]} != {(n_realizations, num_classes)}"
      )

  # Rows go to disk as they are produced, so the write overlaps the propagation instead of
  # following it.  The `with` matters because of that: a solve that dies partway now has a file
  # open, and the shard has to be released -- under its `.partial` name -- rather than leaked.
  with ShardWriter(
    path,
    config,
    split=split,
    cn2=cn2,
    n_realizations=n_realizations,
    seed_start=seed_start,
    num_classes=num_classes,
    compression=compression,
  ) as writer:
    for row in range(n_realizations):
      for class_index in range(num_classes):
        if ref_symbols is not None:
          seed = int(ref_seeds[row, class_index])
          coefficients = ref_coeffs[row, class_index]
          symbol = ref_symbols[row, class_index]
          pilots = propagator.run_pilots_only_binned(cn2, seed)
        else:
          seed = sample_seed(seed_start, row, class_index, num_classes)
          # The coefficient jitter is drawn from the medium seed, so the whole sample -- field
          # and transmitter alike -- is reproducible from the one number stored on disk.
          rng = np.random.default_rng(seed)
          coefficients = transmit_coefficients(
            alphabet.coefficients[class_index],
            config.coeff_amp_sigma,
            config.coeff_phase_sigma,
            rng,
          )
          symbol, pilots = propagator.run_binned(coefficients, cn2, seed)
        writer.set(
          row,
          class_index,
          SampleFields(symbol=symbol, pilots=pilots, coefficients=coefficients, seed=seed),
        )
        done += 1
        if progress is not None:
          progress(done, total)

    return writer.write()


def report_progress(label: str, every: int = 25):
  """A progress callback that prints a rate, so a long run is visibly alive.

  Args:
    label: prefix identifying the shard in the output.
    every: print every this many samples, and always on the last one.

  Returns:
    A ``(done, total) -> None`` callback for :func:`generate_shard`.
  """
  start = time.time()

  def callback(done: int, total: int) -> None:
    """Print the rate and an estimate of the time left.

    Args:
      done: samples finished so far.
      total: samples in the shard.
    """
    if done % every and done != total:
      return
    elapsed = time.time() - start
    rate = done / elapsed if elapsed else 0.0
    remaining = (total - done) / rate if rate else 0.0
    print(
      f"  {label}: {done}/{total} samples  {rate:5.1f}/s  eta {remaining / 60:5.1f} min",
      flush=True,
    )

  return callback
