"""Seed allocation for the turbulence media.

**Every ``(realization, class)`` pair gets its own medium.**  The original generator drew one seed
per realization and reused it across all classes, which is a defensible-looking choice that quietly
costs a factor of ``num_classes`` in channel diversity: a shard advertising 3000 samples really
holds 200 independent channels, and a model can learn to identify the medium rather than the
symbol.  It also makes a split by realization leak, because the same medium appears on both sides
of it under different labels.

So seeds are allocated one per *sample*, in contiguous blocks -- one block per shard, laid out so
that no two shards in a dataset ever overlap.  ``check_seed_disjointness`` verifies at manifest
time what :func:`shard_block` guarantees at write time, and because a block is contiguous the check
is a cheap interval comparison rather than a set intersection over millions of integers.

Contiguity is also why the seeds are arithmetic rather than hashed.  A hash gives the same
independence -- ``jax.random.PRNGKey`` decorrelates adjacent integers perfectly well -- but it
cannot be summarised as ``[start, end)``, and the format's guarantee is stated as a range.
"""

from __future__ import annotations

import numpy as np

__all__ = ["sample_seed", "seed_block", "seed_matrix"]


def seed_block(start: int, n_realizations: int, num_classes: int) -> range:
  """The seed block a shard of this size occupies, beginning at ``start``.

  Blocks are laid end to end by :func:`csc.generate.run.plan_shards`, which accumulates the
  starts rather than multiplying an index by a size.  That distinction is not pedantic: splits
  have different realization counts, so their blocks have different lengths, and
  ``index * size`` silently overlaps the moment the sizes stop matching.

  Blocks are allocated across the whole dataset -- every ``(split, Cn2)`` pair -- rather than
  within a split.  Numbering per split would hand two turbulence levels the same seeds, and
  while the *strength* would differ, the underlying random draw would not: the speckle would
  be a scaled copy of itself across the Cn2 grid, which is exactly the correlation that
  seeding per sample is meant to remove.

  Args:
    start: first seed available to this shard.
    n_realizations: independent media in the shard.
    num_classes: symbols per realization.

  Returns:
    The half-open range of seeds the shard owns.

  Raises:
    ValueError: if either size is not positive.
  """
  if n_realizations < 1 or num_classes < 1:
    raise ValueError(f"need positive sizes, got {n_realizations} x {num_classes}")
  return range(start, start + n_realizations * num_classes)


def sample_seed(seed_start: int, row: int, class_index: int, num_classes: int) -> int:
  """The medium seed of one sample within a shard, in row-major order.

  Args:
    seed_start: first seed of the shard's block.
    row: realization index.
    class_index: symbol index within the realization.
    num_classes: symbols per realization, which sets the row stride.

  Returns:
    The seed for that sample.
  """
  return int(seed_start) + row * num_classes + class_index


def seed_matrix(seed_start: int, n_realizations: int, num_classes: int) -> np.ndarray:
  """``(N, C)`` table of medium seeds, in the order the shard stores its samples.

  Args:
    seed_start: first seed of the shard's block.
    n_realizations: rows.
    num_classes: columns.

  Returns:
    ``(N, C)`` int64 seeds, matching what :func:`sample_seed` returns element-wise.
  """
  size = n_realizations * num_classes
  return (seed_start + np.arange(size, dtype=np.int64)).reshape(n_realizations, num_classes)
