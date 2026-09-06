"""The turbulence grid, defined once.

Three places need to agree about which values of ``Cn2`` exist: the generator that writes a shard
per level, the dataset registry that names filtered views of them, and the data configs that ask
for those views by name.  They were three separate literals, and they had drifted -- the generator
wrote ``1.4e-9`` where the registry expected ``1e-9``, so seven of thirteen levels had no
counterpart on the other side.

Most of that disagreement failed loudly, because :meth:`csc.data.registry.DatasetSpec.resolve`
raises when a filter matches no shards.  One case did not: a dataset defined by *excluding* levels
silently excluded nothing, so ``cn2_interp_holdout`` was a copy of ``all_cn2`` and the
interpolation study measured a model trained on the levels it was supposed to have never seen.

This module is a leaf on purpose -- no imports, nothing to initialise -- so both the generation
path and the analysis path can depend on it.
"""

from __future__ import annotations

__all__ = ["CN2_GRID", "CN2_GRID_COARSE", "HELDOUT_EXTRAP", "HELDOUT_INTERP", "heldout_sets"]

#: The study's turbulence grid, ascending, in ``m^-2/3``.  Thirteen levels spanning weak
#: scintillation to saturation, denser at the top because that is where accuracy falls fastest and
#: where the extrapolation study needs resolution.
CN2_GRID: tuple[float, ...] = (
  4.4e-10,
  8.0e-10,
  1.4e-9,
  2.5e-9,
  4.4e-9,
  8.0e-9,
  1.4e-8,
  2.5e-8,
  4.4e-8,
  6.0e-8,
  7.0e-8,
  7.5e-8,
  8.0e-8,
)

#: Six levels for the locally generated ``small`` and ``smoke`` datasets: roughly a decade apart,
#: spanning the same range at a fifth of the shards.  A strict subset of :data:`CN2_GRID`, so a
#: dataset generated with it is a coarsening of the study grid rather than a different experiment.
CN2_GRID_COARSE: tuple[float, ...] = (4.4e-10, 1.4e-9, 4.4e-9, 1.4e-8, 4.4e-8, 8.0e-8)

#: Interior levels withheld from training, for the interpolation study.  Interior on purpose: the
#: model has to interpolate between regimes it has seen rather than extrapolate past them.
HELDOUT_INTERP: tuple[float, ...] = (1.4e-9, 8.0e-9, 2.5e-8)

#: The strongest levels, withheld for the *extrapolation* study.  A harder and more honest question
#: than interpolation: a deployed receiver meets weather it was not trained on, and it meets it at
#: the top of the range rather than in a convenient gap.  Conditioning is supposed to help most
#: here -- the references measure the channel directly, so a conditional model has evidence about a
#: regime it has never seen, while an unconditional one has only its priors.
#:
#: A *contiguous* block at the top, which is what makes it extrapolation: holding out 8e-8 while
#: training on 7.5e-8 would leave the model with turbulence stronger than most of what it is being
#: asked to generalise to.
HELDOUT_EXTRAP: tuple[float, ...] = (7.0e-8, 7.5e-8, 8.0e-8)


def heldout_sets() -> tuple[tuple[float, ...], tuple[float, ...]]:
  """The interpolation and extrapolation held-out levels, made disjoint.

  The two studies must not share a held-out level, or "generalises to unseen turbulence" would mix
  two different claims in one number.  Extrapolation keeps the strongest levels because that is
  what defines it; interpolation gives up anything it would otherwise share, since an interior gap
  has many candidates and the top of the range has only one.

  Returns:
    ``(interpolation, extrapolation)``, disjoint, both subsets of :data:`CN2_GRID`.
  """
  extrapolation = HELDOUT_EXTRAP
  interpolation = tuple(c for c in HELDOUT_INTERP if c not in extrapolation)
  return interpolation, extrapolation


# A held-out level that is not on the grid excludes nothing, which is the one failure mode here
# that is silent.  Checking at import means it cannot ship.
_missing = sorted(set(CN2_GRID_COARSE + HELDOUT_INTERP + HELDOUT_EXTRAP) - set(CN2_GRID))
if _missing:  # pragma: no cover - a guard against editing one tuple and not the other
  raise ValueError(
    f"these levels are referenced but not generated: {_missing}. "
    f"Every held-out and coarse-grid level must be a member of CN2_GRID {list(CN2_GRID)}."
  )
del _missing
