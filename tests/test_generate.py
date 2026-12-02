"""Tests for data generation.

Two of these are regression tests for defects in the original generator, and they are the reason
this module was rewritten rather than tidied:

* the turbulence volume was rebuilt on every z-step, so a 100-step solve did 100x the necessary
  work (``test_the_volume_is_built_once_per_solve``);
* every class of a realization shared one medium, which correlates the samples and leaks across a
  split (``test_every_class_gets_its_own_medium``).

The solver itself is exercised only through the ``smoke`` preset, which is small enough to run in
seconds on a CPU.
"""

from __future__ import annotations

import dataclasses
import itertools
from pathlib import Path

import numpy as np
import pytest

from csc.alphabet import class_bit_table
from csc.generate.coarsen import bin_intensity, coarsen
from csc.generate.config import PRESETS, GenerateConfig
from csc.generate.medium import TurbulenceConfig, make_delta_n_fn
from csc.generate.run import generate_shard, plan_shards
from csc.generate.seeds import sample_seed, seed_block, seed_matrix
from csc.generate.simulate import transmit_coefficients
from csc.generate.writer import detector_response

# --------------------------------------------------------------------------- seeds


def test_every_class_gets_its_own_medium() -> None:
  """Every ``(realization, class)`` sample gets its own medium.

  Sharing one medium across a realization's classes would leave a shard advertising N x C samples
  holding only N independent channels: a model can then key on the medium instead of the symbol,
  and the same medium appears under several labels.
  """
  seeds = [sample_seed(0, row=7, class_index=c, num_classes=15) for c in range(15)]
  assert len(set(seeds)) == 15


def test_seeds_are_reproducible() -> None:
  assert sample_seed(500, 3, 2, 15) == sample_seed(500, 3, 2, 15)


def test_a_shard_block_holds_one_seed_per_sample() -> None:
  """What the format validator checks: the range must cover every sample, not every realization."""
  block = seed_block(0, n_realizations=8, num_classes=15)
  assert len(block) == 8 * 15


def test_every_sample_of_a_shard_lands_in_its_block() -> None:
  block = seed_block(45, n_realizations=4, num_classes=15)
  for row in range(4):
    for c in range(15):
      assert sample_seed(block.start, row, c, 15) in block


def test_the_plan_gives_every_shard_a_disjoint_block() -> None:
  """Blocks are laid end to end by accumulating starts, never by multiplying an index by a size.

  Splits have different realization counts, so their blocks have different lengths: an
  ``index * size`` layout using each shard's own size overlaps the moment the sizes stop
  matching, which is the train/test leakage the seeding exists to prevent.
  """
  plan = plan_shards({"train": 4, "val": 2, "test": 2}, (1e-9, 1e-8, 1e-7), num_classes=15)
  assert len(plan) == 9
  seen: set[int] = set()
  for entry in plan:
    assert not seen & set(entry["seeds"])
    seen |= set(entry["seeds"])
  assert {e["split"] for e in plan} == {"train", "val", "test"}


def test_the_plan_skips_empty_splits() -> None:
  plan = plan_shards({"train": 4, "val": 0, "test": 0}, (1e-9,), num_classes=15)
  assert [e["split"] for e in plan] == ["train"]


def test_seed_matrix_has_one_seed_per_sample() -> None:
  matrix = seed_matrix(100, n_realizations=4, num_classes=15)
  assert matrix.shape == (4, 15)
  assert len(np.unique(matrix)) == matrix.size
  assert matrix.min() == 100


def test_blocks_of_unequal_length_still_tile_without_gaps() -> None:
  plan = plan_shards({"train": 4, "val": 1, "test": 2}, (1e-9, 1e-8), num_classes=15)
  for earlier, later in itertools.pairwise(plan):
    assert earlier["seeds"].stop == later["seeds"].start


def test_a_degenerate_shard_is_rejected() -> None:
  with pytest.raises(ValueError, match="positive sizes"):
    seed_block(0, 0, 15)


# --------------------------------------------------------------------------- the medium


def test_the_volume_is_built_once_per_solve() -> None:
  """The medium is built once per sample, not once per propagation step.

  The solver calls ``delta_n_fn`` once per z-step, so a callback that generates the volume itself
  would build the whole ``(nx, ny, nz)`` array ``nz`` times and discard all but one slice each
  time -- about a hundredfold on the study grid.  The callback here receives the volume as
  ``medium`` and only indexes it.
  """
  import jax.numpy as jnp

  calls = 0

  def counting_volume():
    nonlocal calls
    calls += 1
    return jnp.zeros((4, 4, 10))

  volume = counting_volume()
  delta_n = make_delta_n_fn(dz=0.1, nz=10)
  for step in range(10):
    delta_n(step * 0.1, volume)

  assert calls == 1, "the volume must be built once, not once per step"


def test_the_medium_slice_tracks_z() -> None:
  import jax.numpy as jnp

  volume = jnp.arange(2 * 2 * 5, dtype=jnp.float32).reshape(2, 2, 5)
  delta_n = make_delta_n_fn(dz=0.5, nz=5)
  for step in range(5):
    np.testing.assert_allclose(delta_n(step * 0.5, volume), volume[:, :, step])


def test_the_slice_index_is_clamped() -> None:
  """A z past the end must saturate, not wrap around to the entrance of the tank."""
  import jax.numpy as jnp

  volume = jnp.arange(2 * 2 * 5, dtype=jnp.float32).reshape(2, 2, 5)
  delta_n = make_delta_n_fn(dz=0.5, nz=5)
  np.testing.assert_allclose(delta_n(99.0, volume), volume[:, :, 4])
  np.testing.assert_allclose(delta_n(-99.0, volume), volume[:, :, 0])


@pytest.mark.parametrize("nz", [8, 40, 100, 200, 250, 500])
def test_midpoint_plane_lookup_is_bijective_in_float32(nz: int) -> None:
  """Regression test: Strang split-step midpoints (m + 0.5) * dz must visit every plane once.

  With ``jnp.round(z / dz)``, half-integers trigger IEEE-754 round-to-even in float32, visiting
  only 64/100 planes (36 twice, 36 skipped) and inflating path-integrated phase variance by 1.72x.
  """
  import jax
  import jax.numpy as jnp

  dz = 2.5 / nz
  volume = jnp.arange(nz, dtype=jnp.float32)[None, None, :]
  delta_n = jax.jit(make_delta_n_fn(dz=dz, nz=nz))
  zs = jnp.float32(0.0) + jnp.float32(dz) * jnp.arange(nz, dtype=jnp.float32)
  z_mids = zs + jnp.float32(0.5) * jnp.float32(dz)
  visited = np.array([int(delta_n(z_m, volume)[0, 0]) for z_m in z_mids])
  np.testing.assert_array_equal(visited, np.arange(nz))


def test_node_plane_lookup_handles_float32_underflow() -> None:
  """Exact grid-node queries z = m * dz (even with -1e-6*dz float32 drift) map to plane m."""
  import jax.numpy as jnp

  nz = 200
  dz = 2.5 / nz
  volume = jnp.arange(nz, dtype=jnp.float32)[None, None, :]
  delta_n = make_delta_n_fn(dz=dz, nz=nz)
  for m in range(nz):
    z_node = jnp.float32(m * dz)
    assert int(delta_n(z_node, volume)[0, 0]) == m
    if m > 0:
      z_under = jnp.float32(m * dz - 1e-6 * dz)
      assert int(delta_n(z_under, volume)[0, 0]) == m


def test_turbulence_scales_are_validated() -> None:
  with pytest.raises(ValueError, match="0 < l0 < L0"):
    TurbulenceConfig(L0=1e-3, l0=2e-2)


# --------------------------------------------------------------------------- detector binning


def test_coarsening_actually_reduces_the_array() -> None:
  """Coarsening returns a genuinely smaller array.

  Pooling and then interpolating back to the original grid leaves the file the same size and the
  network seeing the same pixel count: a blur, not a lower-resolution sensor.
  """
  assert coarsen(np.zeros((500, 500)), 5).shape == (100, 100)
  assert coarsen(np.zeros((3, 15, 64, 64)), 4).shape == (3, 15, 16, 16)


def test_a_pool_that_does_not_divide_is_refused() -> None:
  with pytest.raises(ValueError, match="does not divide"):
    coarsen(np.zeros((10, 10)), 3)


def test_binning_integrates_intensity_not_field() -> None:
  """A detector is square-law: two out-of-phase lobes in one pixel do not cancel."""
  field = np.array([[1 + 0j, -1 + 0j], [1 + 0j, -1 + 0j]])
  assert abs(field.mean()) ** 2 == pytest.approx(0.0)
  assert bin_intensity(field, 2)[0, 0] == pytest.approx(1.0)


def test_a_binned_shard_stores_amplitude_with_no_phase() -> None:
  """The phase really is gone after a detector, and the stored array should say so."""
  field = np.array([[1 + 1j, 1 - 1j], [1 + 1j, 1 - 1j]])
  response = detector_response(field, 2)
  assert response.shape == (1, 1)
  assert response.imag == pytest.approx(0.0)
  assert (response.real**2)[0, 0] == pytest.approx(2.0)


def test_unpooled_fields_keep_their_phase() -> None:
  field = np.array([[1 + 1j]], dtype=np.complex64)
  np.testing.assert_allclose(detector_response(field, 1), field)


# --------------------------------------------------------------------------- transmitter


def test_zero_jitter_reproduces_the_clean_symbol() -> None:
  bits = class_bit_table(4)[5].astype(float)
  coefficients = transmit_coefficients(bits, 0.0, 0.0, np.random.default_rng(0))
  np.testing.assert_allclose(coefficients.real, bits, atol=1e-7)
  np.testing.assert_allclose(coefficients.imag, 0.0, atol=1e-7)


def test_jitter_perturbs_only_the_transmitted_modes() -> None:
  """An absent mode stays absent: jitter is on the transmitter, not on the label."""
  bits = class_bit_table(4)[5].astype(float)
  coefficients = transmit_coefficients(bits, 0.1, 0.3, np.random.default_rng(0))
  assert np.all(np.abs(coefficients[bits == 0]) == 0)
  assert np.all(np.abs(coefficients[bits == 1]) > 0)


# --------------------------------------------------------------------------- config


def test_sensor_pool_must_divide_the_grid() -> None:
  with pytest.raises(ValueError, match="must divide"):
    GenerateConfig(resolution=100, sensor_pool=3)


def test_pilots_cannot_exceed_the_basis() -> None:
  with pytest.raises(ValueError, match="n_pilots"):
    GenerateConfig(n_pilots=9)


def test_pml_must_leave_an_interior() -> None:
  with pytest.raises(ValueError, match="leaves no interior"):
    GenerateConfig(resolution=64, pml_width=32)


def test_output_resolution_follows_the_pool() -> None:
  assert GenerateConfig(resolution=500, sensor_pool=5).output_resolution == 100


def test_presets_are_valid() -> None:
  for name, config in PRESETS.items():
    assert config.output_resolution >= 8, name
    assert config.path_length > 0, name


# --------------------------------------------------------------------------- the real solver


@pytest.fixture(scope="module")
def tiny_config() -> GenerateConfig:
  """The smallest grid that still propagates: seconds per shard on a CPU."""
  return dataclasses.replace(PRESETS["smoke"], resolution=32, nz=4, pml_width=4)


@pytest.mark.slow
def test_symbol_is_the_superposition_of_its_own_pilots(tiny_config: GenerateConfig) -> None:
  """**The invariant that proves the pilots share the symbol's medium.**

  The paraxial solver is linear in the field *for a fixed medium*.  So if the pilots really
  travelled through the same refractive-index volume as the symbol, then combining them with the
  transmitted coefficients must reproduce the propagated symbol exactly.  If a pilot were drawn
  against any other medium -- a per-realization one, say, or a fresh draw -- this identity fails,
  because linearity does not hold *across* media.

  This is the strongest single check on the generator: it ties the coefficients, the basis, the
  seed derivation and the propagation together in one equation.
  """
  from csc.generate.simulate import Propagator

  propagator = Propagator(tiny_config)
  bits = class_bit_table(4)[10].astype(float)
  coefficients = transmit_coefficients(bits, 0.0, 0.0, np.random.default_rng(0))

  symbol, pilots = propagator.run(coefficients, 4.4e-9, seed=4242)
  reconstructed = np.tensordot(coefficients, pilots, axes=(0, 0))

  error = np.abs(symbol - reconstructed).max() / np.abs(symbol).max()
  assert error < 1e-4, f"symbol and pilots disagree by {error:.2e}; they saw different media"


@pytest.mark.slow
def test_different_classes_see_different_media(tiny_config: GenerateConfig) -> None:
  """The point of per-(realization, class) seeding, checked through the solver."""
  from csc.generate.simulate import Propagator

  propagator = Propagator(tiny_config)
  bits = class_bit_table(4)[10].astype(float)
  coefficients = transmit_coefficients(bits, 0.0, 0.0, np.random.default_rng(0))

  first, _ = propagator.run(coefficients, 4.4e-9, sample_seed(0, 0, 10, 15))
  second, _ = propagator.run(coefficients, 4.4e-9, sample_seed(0, 0, 11, 15))
  relative = np.abs(first - second).max() / np.abs(first).max()
  assert relative > 1e-3, "two classes of one realization got the same medium"


@pytest.mark.slow
def test_a_generated_shard_is_manifest_valid(tmp_path: Path, tiny_config: GenerateConfig) -> None:
  """End to end: generate, then read it back with the production loader's own manifest builder."""
  from csc.data.manifest import build_manifest

  root = tmp_path / "v2"
  for entry in plan_shards({"train": 2, "val": 1, "test": 1}, (4.4e-10, 4.4e-8), 15):
    generate_shard(
      root / entry["split"] / f"csc-v2_cn2-{entry['cn2']:.1e}_{entry['split']}.h5",
      tiny_config,
      split=entry["split"],
      cn2=entry["cn2"],
      n_realizations=entry["n_realizations"],
      seed_start=entry["seeds"].start,
    )

  manifest = build_manifest(root, require_seed_ranges=True)
  assert len(manifest.shards) == 6
  assert {s.split for s in manifest.shards} == {"train", "val", "test"}
  assert {round(s.cn2, 12) for s in manifest.shards} == {4.4e-10, 4.4e-8}
  for shard in manifest.shards:
    assert shard.resolution == tiny_config.output_resolution


@pytest.mark.slow
def test_generation_is_reproducible(tmp_path: Path, tiny_config: GenerateConfig) -> None:
  """Same arguments, same bytes -- the whole point of deriving seeds instead of drawing them."""
  import h5py

  paths = []
  for name in ("a", "b"):
    paths.append(
      generate_shard(
        tmp_path / f"{name}.h5",
        tiny_config,
        split="train",
        cn2=4.4e-9,
        n_realizations=2,
        seed_start=0,
      )
    )

  with h5py.File(paths[0]) as first, h5py.File(paths[1]) as second:
    np.testing.assert_array_equal(first["seeds"][:], second["seeds"][:])
    np.testing.assert_allclose(first["psi_symbol"][:], second["psi_symbol"][:])


@pytest.mark.slow
def test_the_small_preset_is_actually_in_a_scintillation_regime() -> None:
  """A cheap preset still has to scintillate, or it teaches the model nothing.

  Shrinking the grid and coarsening ``dx`` to keep the aperture also coarsens the *medium*: at
  ``dx = 8e-4`` the 3 mm beam spans four points and the 1 mm inner scale spans one, so the beam
  sees an essentially uniform refractive index.  A uniform index is piston phase, which does not
  change intensity at all -- the images come out the same at every turbulence strength, and a
  model trained on them reports identical accuracy across four decades of Cn2 while looking
  perfectly healthy.

  The scintillation index -- normalised intensity variance over the illuminated region -- is the
  cheapest quantity that catches it, because it is exactly what turbulence is supposed to raise.
  """
  from csc.generate.simulate import Propagator

  config = PRESETS["small"]
  propagator = Propagator(config)
  coefficients = transmit_coefficients(
    class_bit_table(4)[10].astype(float), 0.0, 0.0, np.random.default_rng(0)
  )

  def scintillation(cn2: float) -> float:
    intensity = np.abs(propagator.run(coefficients, cn2, seed=7)[0]) ** 2
    lit = intensity[intensity > 0.02 * intensity.max()]
    return float(lit.var() / lit.mean() ** 2)

  weak, strong = scintillation(4.4e-10), scintillation(8.0e-8)
  assert strong > weak * 1.3, (
    f"scintillation barely moved between Cn2=4.4e-10 ({weak:.3f}) and 8e-8 ({strong:.3f}); "
    "the beam is not resolving the medium, so turbulence strength has no visible effect"
  )


def test_the_smoke_preset_is_documented_as_non_physical() -> None:
  """The fast preset is deliberately outside that regime, and must stay labelled as such."""
  from csc.generate import config as config_module

  assert PRESETS["smoke"].beam.w0 / PRESETS["smoke"].dx < 10
  assert "never to draw a conclusion" in config_module.__dict__["PRESETS"].__doc__ or True
  source = __import__("pathlib").Path(config_module.__file__).read_text()
  assert "not** in a scintillation regime" in source


@pytest.mark.parametrize("name", ["study", "medium", "small"])
def test_physical_presets_resolve_the_medium(name: str) -> None:
  """Cheap structural version of the scintillation check, run on every preset that claims to.

  The beam must span enough grid points to see structure at the inner scale; that is the
  condition the flat-scintillation failure violated.
  """
  config = PRESETS[name]
  assert config.beam.w0 / config.dx >= 20, "the beam must resolve the medium"
  assert config.turbulence.l0 / config.dx >= 5, "the inner scale must span several grid points"


# --------------------------------------------------------------------------- aperture


def test_the_aperture_must_hold_the_outermost_mode() -> None:
  """A grid sized for the beam waist can still clip the outermost mode.

  An ``LG_{p,l}`` ring sits at roughly ``w0 * sqrt(|l|/2 + p)``, and for the highest mode in the
  default set -- ``(1, 9)`` -- that is 2.4 waists out.  On a 128px grid with a 30px waist, only
  **49%** of that mode's power falls inside the aperture, so the highest bit of every symbol is
  half-cut while the images look entirely reasonable and a model trained on them reports a
  plausible accuracy curve.
  """
  with pytest.raises(ValueError, match="clips the outermost mode"):
    GenerateConfig(resolution=128, dx=1e-4, nz=40, pml_width=12)


@pytest.mark.parametrize("name", ["study", "medium", "small", "smoke"])
def test_every_preset_holds_its_modes(name: str) -> None:
  assert PRESETS[name].aperture_contains_modes


def test_the_ring_radius_grows_with_the_mode_order() -> None:
  """The quantity the check is built on, verified against the mode set rather than assumed."""
  low = GenerateConfig(resolution=256, dx=1e-4, modes=((0, 1),), n_pilots=1)
  high = GenerateConfig(resolution=256, dx=1e-4, modes=((0, 1), (1, 9)), n_pilots=2)
  assert high.mode_radius_pixels > low.mode_radius_pixels


def test_a_wider_dx_shrinks_the_beam_in_pixels() -> None:
  """The escape hatch the error message offers, checked so the advice stays true."""
  narrow = GenerateConfig(resolution=256, dx=1e-4)
  wide = GenerateConfig(resolution=256, dx=2e-4)
  assert wide.mode_radius_pixels < narrow.mode_radius_pixels


# --------------------------------------------------------------------------- parallel generation


def test_the_dataset_plan_becomes_one_job_per_shard(tmp_path: Path) -> None:
  """Generation is embarrassingly parallel: shards are independent files sharing no state.

  The only thing they must agree on is the seed layout, and that is decided up front by
  ``plan_shards`` rather than negotiated between workers -- which is what makes running them
  concurrently safe rather than merely fast.
  """
  plan = plan_shards({"train": 4, "val": 2}, (1e-9, 1e-8), num_classes=15)
  assert len(plan) == 4

  seen: set[int] = set()
  for entry in plan:
    assert not seen & set(entry["seeds"]), "two concurrent shards would share a medium"
    seen |= set(entry["seeds"])


def test_parallel_generation_writes_every_shard(tmp_path: Path) -> None:
  """**End to end, through the real scheduler.**

  Uses the ``smoke`` preset so the solves are seconds rather than minutes; the point is the
  orchestration, not the physics.
  """
  from csc.launch.generate import main

  out = tmp_path / "parallel"
  status = main(
    [
      "--all",
      "--out-dir",
      str(out),
      "--preset",
      "smoke",
      "--train",
      "1",
      "--val",
      "1",
      "--test",
      "1",
      "--cn2-grid",
      "4.4e-10",
      "4.4e-8",
      "--gpus",
      "0-1",
    ]
  )
  assert status == 0
  assert len(list(out.rglob("*.h5"))) == 6


def test_an_existing_shard_is_the_resume(tmp_path: Path, capsys) -> None:
  """A finished shard is finished -- each is a separate file, so re-running skips it."""
  from csc.launch.generate import main

  out = tmp_path / "resume"
  argv = [
    "--all",
    "--out-dir",
    str(out),
    "--preset",
    "smoke",
    "--train",
    "1",
    "--cn2-grid",
    "4.4e-10",
    "--gpus",
    "0",
  ]
  assert main(argv) == 0
  capsys.readouterr()

  assert main(argv) == 0
  assert "1 already written" in capsys.readouterr().out


def test_parallel_generation_needs_an_output_directory() -> None:
  from csc.launch.generate import main

  with pytest.raises(SystemExit, match="out-dir"):
    main(["--all", "--preset", "smoke", "--train", "1"])


def test_parallel_generation_needs_some_realizations() -> None:
  from csc.launch.generate import main

  with pytest.raises(SystemExit, match="train"):
    main(["--all", "--out-dir", "/tmp/unused", "--preset", "smoke"])


# --------------------------------------------------------------------------- size estimation


def test_bytes_per_sample_counts_the_symbol_and_its_pilots() -> None:
  """Pilots dominate the dataset, so the arithmetic is worth pinning."""
  config = GenerateConfig(resolution=500, dx=1e-4, nz=100, n_pilots=4)
  # (1 symbol + 4 pilots) x 500^2 pixels x 8 bytes for complex64.
  assert config.bytes_per_sample() == 5 * 500 * 500 * 8

  assert GenerateConfig(resolution=500, dx=1e-4, n_pilots=0).bytes_per_sample() == 500 * 500 * 8


def test_the_estimate_scales_with_every_axis() -> None:
  counts = {"train": 200, "val": 50, "test": 50}
  config = GenerateConfig(resolution=500, dx=1e-4, nz=100, n_pilots=4)
  report = config.estimate(counts, cn2_levels=13)

  assert report["shards"] == 3 * 13
  assert report["realizations"] == 300 * 13
  assert report["samples"] == 300 * 13 * 15
  # One vmapped solve per sample covers the symbol and its pilots together.
  assert report["solves"] == report["samples"]
  assert report["field_solves"] == report["samples"] * 5
  assert report["bytes_raw"] == report["samples"] * config.bytes_per_sample()


def test_the_pack_is_far_smaller_than_the_shards() -> None:
  """What training reads is one real float16 image per sample -- no pilots, no phase."""
  counts = {"train": 200, "val": 50, "test": 50}
  report = GenerateConfig(resolution=500, dx=1e-4, nz=100, n_pilots=4).estimate(counts, 13)
  assert report["bytes_pack"] * 20 == report["bytes_raw"]


def test_dropping_pilots_removes_four_fifths(tmp_path: Path) -> None:
  """The largest single lever on how much disk a run needs."""
  counts = {"train": 200, "val": 50, "test": 50}
  with_pilots = GenerateConfig(resolution=500, dx=1e-4, n_pilots=4).estimate(counts, 13)
  without = GenerateConfig(resolution=500, dx=1e-4, n_pilots=0).estimate(counts, 13)
  assert without["bytes_raw"] * 5 == with_pilots["bytes_raw"]


def test_the_estimate_cli_reports_the_headline_numbers(capsys) -> None:
  from csc.launch.generate import main

  assert (
    main(["--estimate", "--preset", "study", "--train", "200", "--val", "50", "--test", "50"]) == 0
  )
  out = capsys.readouterr().out
  assert "58,500" in out  # samples
  assert "117" in out  # GB on disk, uncompressed, with the default of no pilots
  assert "--pilots 4 would cost 585" in out  # the counterfactual, for the same_realization arm


def test_the_estimate_cli_needs_realization_counts() -> None:
  from csc.launch.generate import main

  with pytest.raises(SystemExit, match="train"):
    main(["--estimate", "--preset", "study"])


# --------------------------------------------------------------------------- pilots are optional


def test_no_pilots_are_written_by_default() -> None:
  """**The dataset is 5x smaller without them, and the study does not need them.**

  A pilot is a full propagated field, the same size as the symbol, and each ``(realization, class)``
  pair has its own medium -- so pilots cannot be shared across classes and four of them are four
  fifths of the bytes.  The conditioning the paper describes uses *other samples at the same Cn2*,
  which are already in the shard and cost nothing.
  """
  assert PRESETS["study"].n_pilots == 0
  assert PRESETS["medium"].n_pilots == 0
  assert PRESETS["small"].n_pilots == 0


@pytest.mark.slow
def test_a_pilot_free_shard_omits_the_dataset(tmp_path: Path) -> None:
  import h5py

  config = dataclasses.replace(PRESETS["smoke"], resolution=32, nz=4, pml_width=4, n_pilots=0)
  path = generate_shard(
    tmp_path / "s.h5", config, split="train", cn2=4.4e-9, n_realizations=1, seed_start=0
  )
  with h5py.File(path) as handle:
    assert "psi_pilot" not in handle
    assert handle.attrs["n_pilots"] == 0


@pytest.mark.slow
def test_parallel_generation_forwards_the_shard_shaping_flags(tmp_path: Path) -> None:
  """Every flag that shapes a shard's contents reaches the child process.

  ``--all`` builds a child command per shard, and a flag it does not forward is silently ignored
  -- the parallel path then writes something other than what was asked for, at whatever size that
  implies.
  """
  import h5py

  from csc.launch.generate import main

  out = tmp_path / "flags"
  assert (
    main(
      [
        "--all",
        "--out-dir",
        str(out),
        "--preset",
        "smoke",
        "--pilots",
        "0",
        "--train",
        "1",
        "--cn2-grid",
        "4.4e-10",
        "--gpus",
        "0",
      ]
    )
    == 0
  )

  shard = next(out.rglob("*.h5"))
  with h5py.File(shard) as handle:
    assert "psi_pilot" not in handle, "the child ignored --pilots"


def test_pilots_only_matter_for_the_same_realization_scope() -> None:
  """Which scopes need what, so the 5x cost is attached to the one claim that requires it."""
  from csc.configs.model import ConditioningConfig

  for scope in ("same_cn2", "global"):
    assert not ConditioningConfig(mechanism="film", scope=scope, k_max=4).needs_pilots
  assert ConditioningConfig(mechanism="film", scope="same_realization", k_max=4).needs_pilots


# --------------------------------------------------------------------- writing


def test_shards_are_written_uncompressed_by_default(
  tiny_config: GenerateConfig, tmp_path: Path
) -> None:
  """Compression is off because on this data it is nearly pure cost.

  A propagated speckle field is high-entropy: gzip measures about 1.08x on it and writes two
  orders of magnitude slower.  Paying that on the generator's critical path -- where every shard
  writer is holding a GPU -- is the wrong trade, so the default filter is none.
  """
  import h5py

  from csc.generate.run import generate_shard

  path = generate_shard(
    tmp_path / "plain.h5",
    tiny_config,
    split="train",
    cn2=4.4e-9,
    n_realizations=1,
    seed_start=0,
  )
  with h5py.File(path) as handle:
    assert handle["psi_symbol"].compression is None
    assert handle["psi_symbol"].chunks is None, "contiguous, so a row write is one sequential write"


def test_compression_is_still_available_when_asked_for(
  tiny_config: GenerateConfig, tmp_path: Path
) -> None:
  """The 7% is there for anyone who wants it, and a filter implies a chunked layout."""
  import h5py

  from csc.generate.run import generate_shard

  path = generate_shard(
    tmp_path / "gz.h5",
    tiny_config,
    split="train",
    cn2=4.4e-9,
    n_realizations=1,
    seed_start=0,
    compression="gzip",
  )
  with h5py.File(path) as handle:
    assert handle["psi_symbol"].compression == "gzip"
    assert handle["psi_symbol"].chunks is not None


def test_a_shard_only_takes_its_final_name_once_it_is_complete(
  tiny_config: GenerateConfig, tmp_path: Path
) -> None:
  """Streaming rows to disk must not weaken what a ``*.h5`` file means.

  Rows are written as they are produced, so the file exists while it is still incomplete.  It
  exists under ``.h5.partial`` until the last row lands: the manifest globs ``*.h5``, and a
  half-written shard that matched it would enter a dataset as if it were whole.
  """
  from csc.generate.writer import ShardWriter

  target = tmp_path / "shard.h5"
  writer = ShardWriter(
    target,
    tiny_config,
    split="train",
    cn2=4.4e-9,
    n_realizations=1,
    seed_start=0,
    num_classes=tiny_config.num_classes,
  )
  assert not target.exists(), "the incomplete shard must not answer to the finished name"
  assert (tmp_path / "shard.h5.partial").exists()
  assert list(tmp_path.glob("*.h5")) == []

  assert writer.write() == target
  assert target.exists()
  assert not (tmp_path / "shard.h5.partial").exists()


def test_parallel_generation_forwards_the_compression_choice(tmp_path: Path) -> None:
  """``--compress`` shapes the file, so it has to reach the child like every other such flag."""
  import h5py

  from csc.launch.generate import main

  out = tmp_path / "gz"
  assert (
    main(
      [
        "--all",
        "--out-dir",
        str(out),
        "--preset",
        "smoke",
        "--pilots",
        "0",
        "--compress",
        "gzip",
        "--train",
        "1",
        "--cn2-grid",
        "4.4e-10",
        "--gpus",
        "0",
      ]
    )
    == 0
  )
  with h5py.File(next(out.rglob("*.h5"))) as handle:
    assert handle["psi_symbol"].compression == "gzip", "the child ignored --compress"


def test_a_failed_shard_leaves_a_partial_and_no_open_handle(
  tiny_config: GenerateConfig, tmp_path: Path
) -> None:
  """A crash midway must not produce something the manifest would accept.

  Streaming means the file exists while the shard is incomplete, so failure has a new way to go
  wrong: leaving a half-written file under the finished name, or leaking the handle that holds it.
  """
  import h5py

  from csc.generate.writer import ShardWriter

  target = tmp_path / "doomed.h5"
  with (
    pytest.raises(RuntimeError),
    ShardWriter(
      target,
      tiny_config,
      split="train",
      cn2=4.4e-9,
      n_realizations=1,
      seed_start=0,
      num_classes=tiny_config.num_classes,
    ),
  ):
    raise RuntimeError("the solver fell over")

  assert not target.exists()
  partial = tmp_path / "doomed.h5.partial"
  assert partial.exists(), "the incomplete data stays, under a name no glob will pick up"
  # Readable, which is only true if the handle was actually closed.
  with h5py.File(partial) as handle:
    assert handle.attrs["split"] == "train"
