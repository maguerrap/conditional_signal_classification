"""The paired design behind the conditioning study, shared by every ``pairs_*`` sweep.

The claim under test is narrow and worth stating precisely: **giving a receiver a handful of other
measurements taken through the same turbulence strength makes it decode better.**  Anything that
varies alongside the conditioning weakens the claim, so a cell here varies one thing.

**Each pair is one architecture, twice.**  Same backbone, same widths, same optimiser, same
schedule, same batches, same seed, same data -- and the *same code path* up to the point where the
conditioned twin reads its references.  The only difference is ``ConditioningConfig``: ``none``
against a mechanism that architecture supports, fed a reference set drawn from other realizations
at the symbol's own Cn2.

``init_scale=0`` matters more than it looks.  The modulation generators start at zero, so at step 0
the conditioned model computes *exactly* what its unconditional twin computes -- the two are
numerically identical, not merely similar.  A gap that opens later is therefore attributable to the
references, not to the perturbation of having added a second pathway.

**Eight architectures, not one.**  A single backbone showing a gain is a fact about that backbone.
Eight -- convolutional, modern-convolutional, efficient-convolutional, MLP-only, physics-informed,
and three transformers -- showing the same sign is a fact about the problem.  The mechanism differs
across families because it has to: FiLM for the convolutional models, AdaLN-Zero for the
transformers.  That is not a confound, because nothing is compared *across* pairs; each pair is its
own controlled experiment and the result is the sign of eight differences.

**Geometry is chosen against the real validator, not tabulated.**  Every backbone here has a
minimum feature-map size or a patch divisibility rule, and those bite at different resolutions for
different models.  :func:`_first_valid` walks a candidate list from most capacity to least and
returns the first geometry the model's own ``validate_for_input`` accepts, so the same sweep file
serves a 256px dataset coarsened to 32 and a 500px one coarsened to 50.
"""

from __future__ import annotations

import dataclasses
import os

from _base import CONFIG_ROOT

from csc.configs.base import ConstantSchedule, OptimConfig, TrainConfig
from csc.configs.data import DataConfig
from csc.configs.experiment import EvalConfig, ExperimentConfig
from csc.configs.loader import load_module
from csc.configs.model import ConditioningConfig, ModelConfig
from csc.models.backbones.cnn import CNNConfig
from csc.models.backbones.convnext import ConvNeXtConfig
from csc.models.backbones.mixer import MixerConfig
from csc.models.backbones.modal_projection import ModalProjectionConfig
from csc.models.backbones.resnet import ResNetConfig
from csc.models.backbones.shufflenet import ShuffleNetV2Config
from csc.models.backbones.swin import SwinConfig
from csc.models.backbones.vit import ViTConfig

#: References per example.  ``k_train="uniform"`` means one model covers every K from 1 to 4
#: rather than needing a model per K.
K_MAX = 4

#: The transverse waist in pixels at the *native* grid: ``w0 / dx`` is 3 mm / 0.1 mm for every
#: preset that matters here.  Coarsening scales it down with everything else.
WAIST_PIXELS_NATIVE = 30.0


#: The turbulence scenarios, and the dataset views each trains and is scored on.
#:
#: All three read the *same shards*; they differ only by a filter on Cn2, so a scenario costs a
#: pack rather than a generation run.
#:
#: ``all``
#:     Every level, trained and tested.  Does conditioning help at a turbulence strength the
#:     model has seen?
#: ``extrap``
#:     Train on the weakest ten, score the strongest three unseen.  The question conditioning
#:     should win most: an unconditional model meeting turbulence stronger than anything in its
#:     training set has only its priors, while a conditional one has a measurement of the channel
#:     it is decoding.
#: ``interp``
#:     Train with three interior levels removed, score on exactly those.  The easier
#:     generalisation, and the control on reading ``extrap`` as channel information rather than a
#:     turbulence-strength prior.
SCENARIOS = ("all", "extrap", "interp")

#: ``scenario -> (train view, val view, extra test view)``, relative to a dataset family.
_SCENARIO_VIEWS = {
  "all": ("train/all_cn2", "val/all_cn2", "test/all_cn2"),
  "extrap": ("train/cn2_extrap_holdout", "val/cn2_extrap_holdout", "test/cn2_extrap_only"),
  "interp": ("train/cn2_interp_holdout", "val/cn2_interp_holdout", "test/cn2_interp_only"),
}


def _family(dataset: str) -> str:
  """The dataset family a registered name belongs to.

  Args:
    dataset: a name like ``lg15/res500_bin1/train/all_cn2``.

  Returns:
    Everything but the trailing ``<split>/<selection>`` -- ``lg15/res500_bin1`` here.
  """
  return dataset.rsplit("/", 2)[0]


#: Side length the reference encoder is aimed at.  The encoder runs over ``B * K`` images, so at
#: the symbol's own 500px its first convolution alone allocates 4.1 GB at ``B=64, K=4`` -- enough
#: to put a conditional model out of memory before the classifier has been built.  It only has to
#: characterise the channel, which survives a coarse grid.
REFERENCE_TARGET = 100


def _reference_resolution(resolution: int) -> int:
  """Side length to reduce the references to, at a given symbol resolution.

  Args:
    resolution: what the classifier receives.

  Returns:
    The largest divisor of ``resolution`` at or below :data:`REFERENCE_TARGET` -- a divisor
    because the reduction is an area average, and the largest such because there is no reason to
    discard more than the memory requires.  Returns ``resolution`` itself when it is already at
    or below the target.
  """
  if resolution <= REFERENCE_TARGET:
    return resolution
  return max(d for d in range(1, REFERENCE_TARGET + 1) if resolution % d == 0)


#: Tokens a patch-based backbone is aimed at.  196 is the usual 14x14 budget: enough spatial
#: structure for attention to have something to do, few enough that a transformer is affordable.
TOKEN_TARGET = 196


def _patch_sizes(resolution: int) -> list[int]:
  """Patch sizes that tile ``resolution``, best token budget first.

  Ordering matters because :func:`_first_valid` takes the first candidate that validates.  Sorting
  by size would hand a 500px input a 125px patch -- sixteen tokens, which throws away almost every
  pixel the dataset was generated at.  Sorting by *token count* keeps the model comparable across
  resolutions, which is the whole point of the coarsening arm.

  Args:
    resolution: the input side length.

  Returns:
    Divisors of ``resolution`` between 2 and a quarter of it, ordered by how close the resulting
    token grid comes to :data:`TOKEN_TARGET`.
  """
  ceiling = max(resolution // 4, 2)
  sizes = [d for d in range(2, ceiling + 1) if resolution % d == 0]
  return sorted(sizes, key=lambda d: abs((resolution // d) ** 2 - TOKEN_TARGET))


def _candidates(resolution: int, native: int) -> dict[str, list]:
  """Geometries to try for each backbone, from most capacity to least.

  Only the first one that validates is used, so a list may safely propose a five-stage CNN that
  no 32px input could support.

  Args:
    resolution: what the network will actually receive, after any coarsening.
    native: the dataset's own resolution, which fixes the physical scale of a pixel.

  Returns:
    Backbone name to candidate configs.
  """
  waist = WAIST_PIXELS_NATIVE * resolution / native
  patches = _patch_sizes(resolution)
  return {
    "cnn": [
      CNNConfig(channels=c, norm_groups=4, mlp_hidden=(80, 40), dropout=0.3)
      for c in ((20, 40, 80, 160, 160), (20, 40, 80, 160), (20, 40, 80), (20, 40))
    ],
    "resnet": [
      ResNetConfig(channels=c, blocks_per_stage=(2,) * len(c), norm_groups=8, dropout=0.1)
      for c in ((64, 128, 256, 512), (64, 128, 256), (64, 128))
    ],
    "convnext": [
      ConvNeXtConfig(channels=c, blocks_per_stage=b, stem_patch=2, dropout=0.1)
      for c, b in (
        ((48, 96, 192, 384), (2, 2, 6, 2)),
        ((48, 96, 192), (2, 2, 6)),
        ((48, 96), (2, 2)),
      )
    ],
    "shufflenet": [
      ShuffleNetV2Config(stage_features=f, stem_pool=pool, final_features=512, dropout=0.3)
      for f, pool in (((48, 96, 192), True), ((48, 96, 192), False), ((48, 96), False))
    ],
    "mixer": [
      MixerConfig(resolution=resolution, patch_size=p, dim=192, depth=8, dropout=0.1)
      for p in patches
    ],
    "modal_projection": [
      ModalProjectionConfig(
        resolution=resolution, w0_pixels=waist, hidden=(64, 32), whiten=True, dropout=0.1
      )
    ],
    "vit": [
      ViTConfig(resolution=resolution, patch_size=p, dim=192, depth=6, num_heads=3, dropout=0.1)
      for p in patches
    ],
    # Swin is the fussiest: its token grid halves at every stage and each stage's grid must be
    # divisible by the window, so `tokens` needs a factor of `window * 2**(stages - 1)`.  A 250px
    # input has only one factor of two, so no three-stage configuration tiles at all -- hence the
    # shorter stage lists, which are tried in turn rather than assumed to fit.
    "swin": [
      SwinConfig(
        resolution=resolution,
        patch_size=p,
        window=w,
        dim=96,
        blocks_per_stage=blocks,
        num_heads=heads,
        dropout=0.1,
      )
      for blocks, heads in (((2, 2, 6), (3, 6, 12)), ((2, 6), (3, 6)), ((2,), (3,)))
      for p in patches
      for w in (5, 4, 2)
    ],
  }


#: Which mechanism each backbone is conditioned with.  Convolutional and MLP trunks take FiLM --
#: a per-channel scale and shift.  Transformers take AdaLN-Zero,
#: which modulates the normalisation inside each block and starts from an exact identity.
MECHANISMS = {
  "cnn": "film",
  "resnet": "film",
  "convnext": "film",
  "shufflenet": "film",
  "mixer": "film",
  "modal_projection": "film",
  "vit": "adaln_zero",
  "swin": "adaln_zero",
}

#: The eight pairs, in the order they are launched.  Cheap models first, so a broken sweep fails
#: within minutes rather than after the first transformer has finished.
ORDER = (
  "cnn",
  "modal_projection",
  "shufflenet",
  "mixer",
  "resnet",
  "convnext",
  "vit",
  "swin",
)


def _first_valid(candidates: list, resolution: int, name: str) -> ModelConfig:
  """The first geometry this resolution actually supports.

  Args:
    candidates: configs to try, most capacity first.
    resolution: the input side length the model must accept.
    name: backbone name, for the error message.

  Returns:
    The first candidate whose own ``validate_for_input`` accepts a ``resolution``-square input.

  Raises:
    ValueError: if none of them do, which means the candidate list needs a smaller entry.
  """
  reasons = []
  for candidate in candidates:
    try:
      candidate.validate_for_input(resolution, resolution)
    except ValueError as error:
      reasons.append(str(error))
      continue
    return candidate
  # Only the distinct reasons: a dozen candidates usually fail for two or three reasons, and
  # printing each one's full dataclass repr buries them.
  unique = list(dict.fromkeys(reasons))
  joined = "\n".join(f"  {reason}" for reason in unique)
  raise ValueError(
    f"none of the {len(candidates)} {name} geometries fits {resolution}px:\n{joined}"
  )


def _conditioning(
  mechanism: str | None, scope: str = "same_cn2", resolution: int | None = None
) -> ConditioningConfig:
  """One arm of a pair.

  Args:
    mechanism: the injection mechanism, or ``None`` for the unconditional arm.
    scope: where references come from.  ``"same_cn2"`` is the study; ``"shuffled"`` is the
      capacity control, which keeps the architecture and the parameter count identical while
      breaking the association between a reference set and the symbol it accompanies.
    resolution: what the classifier receives, used to pick the reference resolution.

  Returns:
    The conditioning settings.  The unconditional arm keeps every other field at its neutral
    default, so it never allocates a reference encoder or asks the pipeline for references.
  """
  if mechanism is None:
    return ConditioningConfig(mechanism="none")
  return ConditioningConfig(
    mechanism=mechanism,
    encoder="cnn_deepsets",
    # The whole point of the study: references are other samples that travelled a channel of the
    # same strength, never the symbol's own channel.  They cost nothing to store -- they are
    # already in the shard -- which is why the datasets carry no pilot beams.
    scope=scope,
    embed_dim=128,
    k_max=K_MAX,
    k_train="uniform",
    # The references only characterise the channel, so they are encoded coarser than the symbol.
    # This is what keeps the 500px cell inside a card: see `_reference_resolution`.
    reference_resolution=None if resolution is None else _reference_resolution(resolution),
    # Zero, so the conditioned model is numerically identical to its twin at step 0.
    init_scale=0.0,
  )


def _training(seed: int, steps: int) -> TrainConfig:
  """The schedule both arms of every pair share.

  Args:
    seed: parameter init, shuffling and augmentation seed.
    steps: optimisation steps.

  Returns:
    The training settings.
  """
  return TrainConfig(
    num_epochs=None,
    num_steps=steps,
    batch_size=64,
    seed=seed,
    log_every_steps=100,
    eval_every_steps=250,
    checkpoint_every_steps=500,
    best_metric="val/accuracy",
    best_metric_mode="max",
  )


def pairs(
  *,
  data_name: str,
  resolution: int | None,
  seeds: tuple[int, ...] = (0,),
  steps: int = 3000,
  scope: str = "same_cn2",
  backbones: tuple[str, ...] = ORDER,
  pack_root: str | None = None,
  scenario: str = "all",
) -> list[ExperimentConfig]:
  """Eight paired experiments: each backbone with and without conditioning.

  Args:
    data_name: file stem under ``configs/data/``, e.g. ``"small256"``.
    resolution: what the network receives.  ``None`` keeps the dataset's own resolution;
      an integer coarsens to it in the grain pipeline, by area-averaging blocks of pixels.
    seeds: one pair per backbone per seed.
    steps: optimisation steps, identical for both arms.
    scope: where the conditioned arm's references come from.  ``"same_cn2"`` is the study.
      ``"global"`` is the control -- references drawn from any turbulence level, so the model
      still gets extra images but no information about *this* channel -- and it emits only the
      conditioned arm, because an unconditional model ignores the scope entirely and re-running
      it would be eight identical trainings.
    backbones: which pairs to build.  Narrowing this is how the chain gets smoke-tested end to
      end in a minute rather than a night; the study itself uses all eight.
    pack_root: read packed observables from the layout
      :func:`csc.data.memmap.pack_directory` describes, instead of coarsening the shards on load.
      Sixteen runs read the training split sixteen times and score a dozen test views each, so at
      500px this is the difference between a GPU-bound sweep and a loader-bound one.
    scenario: which turbulence scenario to build -- see :data:`SCENARIOS`.

  Returns:
    ``16 * len(seeds)`` experiments -- ``8 * len(seeds)`` for a control scope -- ordered so both
    arms of a pair run near each other.

  Raises:
    ValueError: if the requested resolution does not divide the dataset's, a named backbone is not
      one of the eight, or the scenario is unknown.
  """
  if scenario not in SCENARIOS:
    raise ValueError(f"unknown scenario {scenario!r}; expected one of {list(SCENARIOS)}")
  unknown = set(backbones) - set(ORDER)
  if unknown:
    raise ValueError(f"unknown backbone(s) {sorted(unknown)}; expected some of {list(ORDER)}")
  module = load_module(CONFIG_ROOT / "data" / f"{data_name}.py")
  base_data: DataConfig = module.get_config()
  native = base_data.array_resolution
  if native is None:
    raise ValueError(f"{data_name} does not pin array_resolution, so it has no native resolution")

  target = native if resolution is None else resolution
  if native % target:
    raise ValueError(
      f"{target}px does not divide the dataset's {native}px. Coarsening area-averages blocks of "
      f"pixels, which needs an integral ratio; use a divisor of {native}."
    )

  # A scenario is a filter on the same shards, so it is a choice of views rather than of data.
  family = _family(base_data.dataset)
  train_view, val_view, extra_test = (f"{family}/{v}" for v in _SCENARIO_VIEWS[scenario])

  # Both arms of a pair see the same pixels either way.  Without a pack, `Resize` box-averages
  # each frame -- and each reference frame, with the identical reduction -- as it is loaded; with
  # one, that reduction already happened at packing time and the loader just reads.
  data = dataclasses.replace(
    base_data, array_resolution=target, dataset=train_view, val_dataset=val_view
  )
  if pack_root is not None:
    from csc.data.memmap import pack_directory

    data = dataclasses.replace(
      data,
      memmap_dir=str(pack_directory(pack_root, target, train_view)),
      val_memmap_dir=str(pack_directory(pack_root, target, val_view)),
      # Evaluation derives one pack per test view from here.  A run is scored on every Cn2 level
      # separately -- that curve is the result -- so naming a dozen directories by hand would be
      # a dozen chances to name one wrong.
      memmap_root=pack_root,
    )

  # Every level is scored separately whatever the scenario, so the report can split the levels a
  # holdout kept from the ones it withheld.  The scenario's own aggregate goes alongside.
  test_datasets = (*module.PER_CN2_TEST, extra_test)
  evaluation = EvalConfig(datasets=test_datasets, save_predictions=True, bootstrap=1000)
  optim = OptimConfig(name="adamw", weight_decay=1e-4, schedule=ConstantSchedule(peak=1e-3))
  candidates = _candidates(target, native)
  tag = "native" if resolution is None else f"coarse{target}"
  if scenario != "all":
    tag = f"{scenario}-{tag}"
  if scope != "same_cn2":
    tag = f"{tag}-{scope}"

  jobs: list[ExperimentConfig] = []
  for seed in seeds:
    for backbone in backbones:
      model = _first_valid(candidates[backbone], target, backbone)
      arms = (("plain", None), ("cond", MECHANISMS[backbone]))
      if scope != "same_cn2":
        # The unconditional arm does not read references at all, so its config is byte-identical
        # to the one the main sweep already trained.  Emitting it here would spend eight
        # trainings re-deriving a number that is already on disk.
        arms = (("cond", MECHANISMS[backbone]),)
      for arm, mechanism in arms:
        jobs.append(
          ExperimentConfig(
            name=f"pairs/{tag}/{backbone}/{arm}/seed{seed}",
            model=dataclasses.replace(model, conditioning=_conditioning(mechanism, scope, target)),
            data=data,
            train=_training(seed, steps),
            optim=optim,
            eval=evaluation,
            tags=("pairs", tag, scenario, backbone, arm, f"seed{seed}"),
          )
        )
  return jobs


def from_environment() -> list[ExperimentConfig]:
  """Build the sweep the ``CSC_PAIRS_*`` variables describe.

  ``scripts/study_conditioning/*.sh`` set these.  Unset, the defaults describe the first cell of
  the study -- the native-resolution sweep on the locally generated ``small`` dataset -- so the
  file still loads and validates without an environment.

  Returns:
    The experiments for this cell of the study.

  Raises:
    ValueError: if ``CSC_PAIRS_RESOLUTION`` is neither ``native`` nor an integer.
  """
  raw = os.environ.get("CSC_PAIRS_RESOLUTION", "native")
  if raw != "native" and not raw.lstrip("-").isdigit():
    raise ValueError(
      f"CSC_PAIRS_RESOLUTION={raw!r} is neither 'native' nor an integer divisor of the "
      "dataset's resolution."
    )
  resolution = None if raw == "native" else int(raw)
  seeds = tuple(int(s) for s in os.environ.get("CSC_PAIRS_SEEDS", "0").split(","))
  return pairs(
    data_name=os.environ.get("CSC_PAIRS_DATA", "small256"),
    resolution=resolution,
    seeds=seeds,
    steps=int(os.environ.get("CSC_PAIRS_STEPS", "10000")),
    scope=os.environ.get("CSC_PAIRS_SCOPE", "same_cn2"),
    scenario=os.environ.get("CSC_PAIRS_SCENARIO", "all"),
    backbones=tuple(os.environ.get("CSC_PAIRS_BACKBONES", ",".join(ORDER)).split(",")),
    pack_root=os.environ.get("CSC_PAIRS_PACKS") or None,
  )
