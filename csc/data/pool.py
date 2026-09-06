"""Deduplicating a shared reference pool at collate time.

**The data half of the P8 fix.**  With ``scope="same_cn2"`` every example in a batch draws its
references from the same small pool, so the collated ``cond`` array holds the same handful of
images repeated once per target: ``B x K`` copies of ``P`` distinct pictures.  Encoding it as it
stands costs ``B x K`` trunk forwards where ``P`` would do -- at the evaluation setting (a pool of
5 realizations x 15 classes, ``B = 256``, ``K = 4``) that is 1024 instead of 75.

Deduplication happens here rather than in the model because here the data is still numpy on the
host, where a dictionary lookup is free.  Under ``jit`` the same operation would need a
content-addressed comparison of ``B x K`` images, which costs more than the encoding it saves.

The references are identified by ``cond_realization_ids``, which the sampler already records for
leakage checking -- so the identity is exact rather than a content hash that could collide, and it
costs nothing extra.
"""

from __future__ import annotations

import numpy as np

__all__ = ["dedupe_references"]


def dedupe_references(
  cond: np.ndarray, ids: np.ndarray, mask: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray] | None:
  """``(B, K, ...)`` references -> ``(P, ...)`` pool plus a ``(B, K)`` index, or ``None``.

  Returns ``None`` when deduplication would not pay for itself -- when the references are nearly
  all distinct, the pool is the same size as the input and the gather is pure overhead.  Refusing
  in that case keeps the optimisation from being a pessimisation on ``scope="same_realization"``,
  where every example genuinely has its own references.

  Padded slots (``mask`` false) are mapped to pool entry 0 and left masked; their content is
  never read, so which entry they point at is arbitrary as long as it is in range.
  """
  if cond.shape[:2] != ids.shape[:2]:
    raise ValueError(f"references {cond.shape[:2]} and ids {ids.shape[:2]} disagree about (B, K)")

  batch, k = ids.shape
  valid = np.ones_like(ids, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)

  unique, inverse = np.unique(ids[valid], return_inverse=True)
  if unique.size >= valid.sum():
    return None  # nothing repeats; a pool would be a copy and the gather pure overhead

  index = np.zeros((batch, k), dtype=np.int32)
  index[valid] = inverse.astype(np.int32)

  # First occurrence of each id, in the order `unique` produced -- so pool[j] is the image every
  # slot with inverse j refers to.
  flat_ids = ids[valid]
  flat_cond = cond[valid]
  first = {}
  for position, identifier in enumerate(flat_ids.tolist()):
    first.setdefault(identifier, position)
  pool = np.stack([flat_cond[first[int(u)]] for u in unique])
  return pool, index
