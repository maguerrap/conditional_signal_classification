"""Choosing the reference measurements a conditional model sees.

This module is where the study's central experimental axis lives, so it is worth being precise
about what each scope actually gives the model.

``same_realization``
    The pilot beams propagated through the *identical* medium as the symbol.  The only scope that
    tests channel inversion, and the expensive one: it needs shards generated with pilots, because
    a reference through the same medium cannot be recovered after the fact.

``same_cn2``
    A different realization at the same turbulence strength.  The default, and what the study uses:
    the references are already in the shard, so it costs no extra storage.  A model conditioned
    this way can learn to estimate turbulence strength rather than to invert a particular channel,
    which is a weaker claim and the one this data supports.

``global``
    Any shard at all.  A control that should destroy most of the benefit.

``shuffled``
    References permuted across the batch.  The null test: if accuracy survives, the model is
    ignoring its references.  Applied at evaluation, in the trainer, not here.

Two properties are enforced rather than hoped for.  **The target never appears in its own reference
set** -- for ``same_cn2`` and ``global`` the sampler rejects its own realization, and
``test_no_target_in_conditioning`` checks it.  And **sampling is deterministic**: the draw is a
function of the example's index and the pipeline seed, so it is reproducible and two worker
processes do not hand out the same reference set.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from csc.configs.model import ConditioningConfig
from csc.data.sources import HDF5ShardSource, SymbolRecord
from csc.data.transforms import to_observable

__all__ = ["SampleConditioning"]

#: How many times to redraw before giving up on avoiding the target's own realization.  With
#: thousands of candidates a collision is rare; the bound just stops a pathological loop on a
#: single-realization shard.
_MAX_REJECTIONS = 32


@dataclasses.dataclass(frozen=True)
class ConditioningResult:
  """Container for conditioning output: `(record, cond, mask, ids)` with a `.chars` attribute."""

  record: SymbolRecord
  cond: np.ndarray
  mask: np.ndarray
  ids: np.ndarray
  chars: np.ndarray | None = None

  def __iter__(self):
    return iter((self.record, self.cond, self.mask, self.ids))

  def __getitem__(self, index: int):
    return (self.record, self.cond, self.mask, self.ids)[index]

  def __len__(self) -> int:
    return 4


@dataclasses.dataclass
class SampleConditioning:
  """Attach ``K_max`` reference measurements to a record, with a validity mask.

  Slots are always allocated at ``K_max`` and masked.  Resizing the batch per example would
  retrigger XLA compilation for every distinct K, which is what makes variable-K training
  impractical -- and variable K is what lets one model serve every K instead of one model per K.
  """

  source: HDF5ShardSource
  config: ConditioningConfig
  #: What to derive from a field, or ``None`` when the source already yields the observable --
  #: which is the case for a memmap pack, where deriving it again would square an intensity.
  observable: str | None = "intensity"
  #: ``True`` during training, where K is drawn per example; ``False`` for evaluation, where
  #: every example gets the full ``K_max`` so results are comparable.
  training: bool = True

  def __post_init__(self) -> None:
    if not self.config.needs_reference_images:
      raise ValueError(
        f"conditioning mechanism {self.config.mechanism!r} takes no reference images; the "
        "pipeline should not attach any"
      )
    if self.config.scope == "shuffled":
      raise ValueError(
        "scope='shuffled' is applied by permuting an already-built batch at evaluation "
        "time, not by sampling; it is a null test, not a source of references"
      )
    if (
      self.config.scope == "same_realization"
      and isinstance(self.source, HDF5ShardSource)
      and not self.source.load_pilots
    ):
      raise ValueError(
        "scope='same_realization' needs pilot beams, but the source was not built to load them"
      )

  def _draw_k(self, rng: np.random.Generator, available: int) -> int:
    """How many references this example gets."""
    if not self.training and self.config.k_eval == 0:
      return 0
    target_k = (
      self.config.k_eval
      if (not self.training and self.config.k_eval is not None)
      else self.config.k_max
    )
    limit = min(target_k, available)
    if limit < 1:
      raise ValueError("no reference measurements are available for this sample")
    if self.training and self.config.k_train == "uniform":
      return int(rng.integers(1, limit + 1))
    return limit

  def _pilot_references(
    self, record: SymbolRecord, rng: np.random.Generator
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """References from the symbol's own medium -- the ``same_realization`` scope."""
    # 1. Dedicated pilot modes if loaded in the record
    if record.pilots is not None:
      pilots = record.pilots
      subset = getattr(self.config, "pilot_subset", None)
      if subset is not None:
        subset_arr = np.asarray(subset, dtype=np.int64)
        available = len(subset_arr)
        k = self._draw_k(rng, available)
        if k == 0:
          return pilots[:0], np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int64)
        if (
          getattr(self.config, "deterministic_pilots", False)
          or self.config.mechanism == "channel_concat"
          or k == available
        ):
          chosen = subset_arr[:k]
        else:
          chosen = np.sort(rng.choice(subset_arr, size=k, replace=False))
        chars = chosen.astype(np.int32)
        return pilots[chosen], chars, np.full(k, record.realization_id, dtype=np.int64)

      available = pilots.shape[0]
      k = self._draw_k(rng, available)
      if k == 0:
        return pilots[:0], np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int64)
      if (
        getattr(self.config, "deterministic_pilots", False)
        or self.config.mechanism == "channel_concat"
        or k == available
      ):
        chosen = np.arange(k, dtype=np.int64)
      else:
        chosen = np.sort(rng.choice(available, size=k, replace=False))
      chars = chosen.astype(np.int32)
      return pilots[chosen], chars, np.full(k, record.realization_id, dtype=np.int64)

    # 2. Characters from the same realization
    shard_spec = self.source.index.shards[record.shard_id]
    num_classes = shard_spec.num_classes
    target_class = record.class_index
    include_target = getattr(self.config, "include_target_in_pilots", False)

    if include_target and getattr(self.config, "target_fed_oracle", False):
      # Oracle sanity check: feed the target answer as the pilot
      k = 1
      chosen = [target_class]
    else:
      candidates = (
        list(range(num_classes))
        if include_target
        else [c for c in range(num_classes) if c != target_class]
      )
      k = self._draw_k(rng, len(candidates))
      if k == 0:
        return (
          np.zeros((0, *record.field.shape), dtype=record.field.dtype),
          np.zeros(0, dtype=np.int32),
          np.zeros(0, dtype=np.int64),
        )
      fixed_char = getattr(self.config, "fixed_pilot_char", None)
      if not self.training and fixed_char is not None:
        chosen = [int(fixed_char)]
        k = 1
      else:
        chosen = list(rng.choice(candidates, size=k, replace=False))

    fields = [self.source.read_field(record.shard_id, record.realization, c) for c in chosen]
    chars = np.asarray(chosen, dtype=np.int32)
    return np.stack(fields), chars, np.full(k, record.realization_id, dtype=np.int64)

  def _pool_references(
    self, record: SymbolRecord, rng: np.random.Generator
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """References from elsewhere in the dataset -- the ``same_cn2`` and ``global`` scopes."""
    index = self.source.index
    if self.config.scope == "same_cn2":
      candidate_shards = [record.shard_id]
    else:
      candidate_shards = list(range(len(index.shards)))

    total = sum(index.shards[s].n_realizations for s in candidate_shards)
    k = self._draw_k(rng, max(total - 1, 1))
    if k == 0:
      return (
        np.zeros((0, *record.field.shape), dtype=record.field.dtype),
        np.zeros(0, dtype=np.int32),
        np.zeros(0, dtype=np.int64),
      )

    fields: list[np.ndarray] = []
    chars: list[int] = []
    realizations: list[int] = []
    seen: set[tuple[int, int]] = set()

    use_pilots = hasattr(self.source, "read_pilot") and all(
      index.shards[s].has_pilots for s in candidate_shards
    )
    if use_pilots:
      n_pilots = index.shards[candidate_shards[0]].n_pilots
      if k <= n_pilots:
        if (
          getattr(self.config, "deterministic_pilots", False)
          or self.config.mechanism == "channel_concat"
          or k == n_pilots
        ):
          pilot_Order = np.arange(k, dtype=np.int32)
        else:
          pilot_Order = np.sort(rng.choice(n_pilots, size=k, replace=False)).astype(np.int32)
      else:
        pilot_Order = rng.integers(0, n_pilots, size=k, dtype=np.int32)

    while len(fields) < k:
      slot = len(fields)
      for _ in range(_MAX_REJECTIONS):
        shard_id = int(rng.choice(candidate_shards))
        shard = index.shards[shard_id]
        realization = int(rng.integers(shard.n_realizations))
        global_id = index.global_realization(shard_id, realization)
        # Never the target's own realization: that would put the symbol's exact channel --
        # and, for the same class, very nearly the symbol itself -- into its own input.
        if global_id == record.realization_id:
          continue
        if (shard_id, realization) in seen:
          continue
        seen.add((shard_id, realization))
        class_index = int(rng.integers(shard.num_classes))
        if use_pilots:
          p_idx = int(pilot_Order[slot])
          fields.append(self.source.read_pilot(shard_id, realization, class_index, p_idx))
          chars.append(p_idx)
        else:
          fields.append(self.source.read_field(shard_id, realization, class_index))
          chars.append(class_index)
        realizations.append(global_id)
        break
      else:  # pragma: no cover - only on a degenerate single-realization dataset
        raise ValueError(
          "could not find a reference from a different realization; the dataset is too "
          "small for this conditioning scope"
        )
    return (
      np.stack(fields),
      np.asarray(chars, dtype=np.int32),
      np.asarray(realizations, dtype=np.int64),
    )

  def __call__(self, record: SymbolRecord, rng: np.random.Generator) -> ConditioningResult:
    """Grain ``random_map`` signature: the RNG is derived per record, deterministically."""
    if not self.training and self.config.k_eval == 0:
      ref_img = (
        record.field if self.observable is None else to_observable(record.field, self.observable)
      )
      k_max = self.config.k_max
      padded = np.zeros((k_max, *ref_img.shape), dtype=np.float32)
      mask = np.zeros(k_max, dtype=np.bool_)
      padded_chars = np.full(k_max, -1, dtype=np.int32)
      padded_ids = np.full(k_max, -1, dtype=np.int64)
      return ConditioningResult(record, padded, mask, padded_ids, chars=padded_chars)

    if self.config.scope == "same_realization":
      fields, chars, realizations = self._pilot_references(record, rng)
    else:
      fields, chars, realizations = self._pool_references(record, rng)

    images = fields if self.observable is None else to_observable(fields, self.observable)
    k = images.shape[0]
    k_max = max(self.config.k_max, k)

    # Pad to K_max with zeros and mark them invalid.  The zeros are never read -- the encoder
    # masks them -- but leaving the slot uninitialised would make batches non-deterministic.
    padded = np.zeros((k_max, *images.shape[1:]), dtype=np.float32)
    padded[:k] = images
    mask = np.zeros(k_max, dtype=np.bool_)
    mask[:k] = True

    padded_chars = np.full(k_max, -1, dtype=np.int32)
    padded_chars[:k] = chars

    padded_ids = np.full(k_max, -1, dtype=np.int64)
    padded_ids[:k] = realizations

    return ConditioningResult(record, padded, mask, padded_ids, chars=padded_chars)


def attach_conditioning(sampler: SampleConditioning):
  """Adapt :class:`SampleConditioning` into a transform producing an :class:`Example`.

  Kept separate so the sampler can be tested on its own, returning raw arrays, without the
  Example bookkeeping getting in the way.
  """
  from csc.data.transforms import Example

  def transform(record: SymbolRecord, rng: np.random.Generator) -> Example:
    result = sampler(record, rng)
    record, cond, mask, ids = result[0], result[1], result[2], result[3]
    chars = getattr(result, "chars", None)
    return Example(
      image=(
        record.field
        if sampler.observable is None
        else to_observable(record.field, sampler.observable)
      ),
      label=record.label,
      log_cn2=record.log_cn2,
      shard_id=record.shard_id,
      realization_id=record.realization_id,
      class_index=record.class_index,
      cond=cond,
      cond_chars=chars,
      cond_mask=mask,
      cond_realization_ids=ids,
    )

  return transform
