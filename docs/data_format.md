# Dataset format (v2)

One HDF5 file per `(split, Cn²)`. Separate files are the whole point: the loader mixes turbulence
levels by *choosing files*, so a new level can be added without regenerating anything, one crash
costs one shard, and a `Cn²`-stratified evaluation is a filter rather than a re-run.

## Layout

```text
/psi_symbol   (N, C, H, W)      complex64   the transmitted symbol after propagation
/seeds        (N, C)            int64       the medium seed of every sample
/coeffs       (N, C, M)         complex64   the transmitter coefficients actually used
/psi_pilot    (N, C, P, H, W)   complex64   optional; reference beams through the *same* medium
```

`N` realizations, `C` symbols (`2^M − 1` for the `subsets` alphabet), `M` modes, `P` pilots.

**`psi_pilot` is absent unless the shard was generated with `--pilots P`.** It is five times the
dataset — a pilot is a full propagated field, and no two `(realization, class)` pairs share a
medium, so pilots cannot be amortised. It buys exactly one thing: `scope="same_realization"`
conditioning, where the references come from the symbol's *own* channel. The conditioning this study
uses instead draws references from other samples at the same Cn² (`scope="same_cn2"`), which needs
nothing beyond `psi_symbol`.

When present, `psi_pilot[i, c, k]` is basis mode `k` propagated through the same refractive-index
volume as `psi_symbol[i, c]` — that identity is what makes `same_realization` meaningful, and it is
checked by a linearity invariant (see below).

## Attributes

Everything needed to regenerate the shard is written into it. A shard whose provenance lives only
in the script that made it is a shard nobody can reproduce in six months.

| Attribute | Meaning |
|---|---|
| `schema_version` | `2`. Version 1 is the legacy `psi_finals` layout, still readable. |
| `cn2`, `split` | Which cell of the dataset this is. |
| `resolution`, `sensor_pool` | What is stored, and the detector binning applied to get it. |
| `sim_resolution`, `dx`, `dz`, `nz` | The solver grid, so the physics is reconstructable. |
| `seed_start`, `seed_end` | The shard's contiguous seed block, `[start, end)`. |
| `n_realizations`, `num_classes`, `n_pilots` | Shape metadata, cross-checked against the datasets. `n_pilots = 0` means no `psi_pilot`. |
| `modes` | The `(p, ℓ)` pairs, so a shard generated with a different mode set is detectable. |
| `coeff_amp_sigma`, `coeff_phase_sigma` | Transmitter jitter widths; zero means a clean transmitter. |
| `phase_preserved` | `False` when `sensor_pool > 1`. See below. |
| `wavelength`, `n0`, `w0`, `power`, `L0`, `l0` | The optics and the turbulence spectrum. |

## Three things that are easy to get wrong

**Seeds are one per *sample*, not per realization.** Every `(realization, class)` pair gets its own
turbulence medium. Sharing one medium across the classes of a realization — what the original
generator did — makes those samples strongly correlated, so a shard advertising `N × C` samples
really holds `N` independent channels, and a split by realization leaks: the same medium appears on
both sides under different labels. `seed_start`/`seed_end` therefore span `N × C` values, and
`build_manifest(..., require_seed_ranges=True)` refuses a shard whose range is too short for its
sample count.

**Blocks are allocated across the whole dataset, not within a split.** Two turbulence levels sharing
a seed block would produce the same random draw at different strengths — the speckle would be a
scaled copy of itself across the Cn² grid. `csc.generate.run.plan_shards` lays every
`(split, Cn²)` block end to end, and `check_seed_disjointness` verifies at load time what that
guarantees at write time.

**A binned shard has no phase.** With `sensor_pool == 1` the complex field is stored as the solver
produced it. With `sensor_pool > 1` the shard records what a square-law detector would measure: the
intensity is integrated over each pixel and the *amplitude* is stored, with zero imaginary part.
That is not a lossy encoding of the field, it is the honest one — a camera destroys the phase — and
`phase_preserved=False` is written alongside so nothing reads the zeros as a real measurement.

## The invariant that checks it all

The paraxial solver is linear in the field *for a fixed medium*. So if the pilots really travelled
through the symbol's own medium, combining them with the transmitted coefficients must reproduce
the propagated symbol:

```
Σᵢ aᵢ · pilotᵢ  ≈  symbol      (to ~1e-4 relative)
```

If a pilot were drawn against any other medium — a per-realization one, or a fresh draw — this
fails, because linearity does not hold *across* media. It ties the coefficients, the basis, the
seed derivation and the propagation together in one equation, and it is the strongest single check
on the generator (`test_symbol_is_the_superposition_of_its_own_pilots`).

It also explains why dropping pilots costs no information: the symbol *is* their superposition, so
a shard with pilots is a shard with five redundant copies of what one array already encodes.

## Aperture

An `LG_{p,ℓ}` ring sits at roughly `w0·√(|ℓ|/2 + p)`, so the highest mode in the default set —
`(1, 9)` — peaks 2.4 waists out. A grid chosen to resolve the *waist* can clip it badly while
looking entirely reasonable: at 128px with a 30px waist, only **49%** of that mode's power is inside
the frame. `GenerateConfig` refuses such a grid rather than producing a dataset whose highest bit is
half-missing.

## Reading it

```python
from csc.data.manifest import build_manifest

manifest = build_manifest("data/v2/small", require_seed_ranges=True)
manifest.save("data/v2/small/manifest.json")
```

The manifest stores `root` relative to itself, so the pair moves together.
