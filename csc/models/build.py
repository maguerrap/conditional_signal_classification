"""Model construction and registry discovery.

Importing this module imports every backbone, which is what runs the ``@MODELS.register``
decorators.  That indirection is the point: ``MODELS.names()`` then enumerates everything that
exists, so ``tests/test_models_shapes.py`` parameterises over the whole zoo without a
hand-maintained list, and a backbone added in six months inherits the shape, determinism and
conditioning tests the moment it lands.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from csc.configs.model import ModelConfig

# Imported for their registration side effects.  The `noqa` markers are deliberate: these names
# are not used here, but removing the imports would empty the registry.
from csc.models.backbones import cnn as _cnn  # noqa: F401
from csc.models.backbones import convnext as _convnext  # noqa: F401
from csc.models.backbones import fno as _fno  # noqa: F401
from csc.models.backbones import funnel_vit as _funnel_vit  # noqa: F401
from csc.models.backbones import mixer as _mixer  # noqa: F401
from csc.models.backbones import modal_projection as _modal  # noqa: F401
from csc.models.backbones import resnet as _resnet  # noqa: F401
from csc.models.backbones import shufflenet as _shufflenet  # noqa: F401
from csc.models.backbones import swin as _swin  # noqa: F401
from csc.models.backbones import vit as _vit  # noqa: F401
from csc.models.backbones import vmamba as _vmamba  # noqa: F401
from csc.registry import MODELS

if TYPE_CHECKING:  # pragma: no cover
  from flax import nnx

  from csc.models.protocol import Classifier

__all__ = [
  "available_models",
  "build_model",
  "config_class",
  "is_modulation_param",
  "make_modulation_filter",
  "parameter_count",
]


def is_modulation_param(path: tuple[Any, ...], value: Any) -> bool:
  """Predicate that returns True for modulation and conditioning parameters, False for backbone."""
  from flax import nnx

  if isinstance(value, nnx.Variable) and not isinstance(value, nnx.Param):
    return False
  path_str = "/".join(str(p).lower() for p in path)
  keywords = (
      "encoder",
      "conditioning_encoder",
      "cond_encoder",
      "film",
      "adaln",
      "gates",
      "modulation",
      "modulators",
      "generator",
      "resampler",
      "lora",
      "xattn",
      "cross_attention",
      "cross_norm",
      "cross_gate",
      "modality",
      "ref_patch",
      "char_embed",
      "fuse",
      "cn2_head",
  )
  return any(kw in path_str for kw in keywords)


def make_modulation_filter(mechanism: str = "film"):
  """Return a parameter filter selecting trainable conditioning params when freezing backbone."""
  if mechanism == "channel_concat":
    from flax import nnx

    def _concat_stem_filter(path: tuple[Any, ...], value: Any) -> bool:
      if isinstance(value, nnx.Variable) and not isinstance(value, nnx.Param):
        return False
      if is_modulation_param(path, value):
        return True
      if not path:
        return False
      first = str(path[0]).lower()
      if first in ("stem", "lift", "patch_embed", "patch"):
        return True
      return (
        first == "blocks"
        and len(path) > 2
        and str(path[1]) == "0"
        and str(path[2]).lower() in ("conv", "norm")
      )

    return _concat_stem_filter
  return is_modulation_param


def available_models() -> list[str]:
  """Every registered backbone name, sorted."""
  return MODELS.names()


def config_class(name: str) -> type[ModelConfig]:
  """Look up a model config class by its registry name."""
  return MODELS.get(name)


def build_model(config: ModelConfig, *, rngs: nnx.Rngs) -> Classifier:
  """Instantiate the model a config describes.

  Thin by design: the config *is* the builder, so this exists only to give callers a single
  import and to keep the check that a config actually produced something usable.
  """
  model = config.build(rngs=rngs)
  for attribute in ("num_classes", "num_modes"):
    if not hasattr(model, attribute):
      raise TypeError(
        f"{type(model).__name__} is missing {attribute!r}; models must satisfy the "
        "Classifier protocol"
      )
  return model


def parameter_count(model: object) -> int:
  """Total number of learnable scalars in a model.

  Used for the golden parameter-count tests, for the efficiency metrics, and for the sweep
  scheduler's memory estimate.
  """
  import jax
  from flax import nnx

  return sum(int(p.size) for p in jax.tree.leaves(nnx.state(model, nnx.Param)))
