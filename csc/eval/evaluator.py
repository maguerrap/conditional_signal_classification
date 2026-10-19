"""Scoring a checkpoint: one pass over the data, then every metric.

The shape of this module is the point.  ``predict`` runs the model once per dataset and produces
arrays; everything after that is arithmetic in :mod:`csc.eval.metrics`.  Adding a metric costs a
function, not a pass over the test set.

Evaluation is deterministic by construction.  Augmentation is off, shuffling is off, the final
batch is kept rather than dropped, and conditioning references are drawn with a fixed seed, so two
evaluations of one checkpoint agree exactly.  Re-randomising the references per call would make a
run's headline number depend on when it was scored.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
import sys

import numpy as np

from csc.alphabet import class_labels
from csc.configs.experiment import ExperimentConfig
from csc.data.manifest import DatasetManifest
from csc.data.pipeline import build_pipeline
from csc.data.registry import resolve_dataset
from csc.eval.metrics.bootstrap import ConfidenceInterval, bootstrap_ci
from csc.eval.metrics.calibration import (
  calibration_metrics,
  fit_temperature,
  reliability_curve,
)
from csc.eval.metrics.classification import (
  accuracy,
  classification_metrics,
  confusion_matrix,
  per_class_scores,
  row_normalise,
)
from csc.eval.metrics.comms import (
  cn2_at_error_threshold,
  comms_metrics,
  error_hamming_distribution,
  mode_marginal_llr,
  per_mode_auroc,
  per_mode_bit_error_rate,
)
from csc.eval.metrics.information import information_metrics
from csc.eval.metrics.selective import risk_coverage_curve, selective_metrics
from csc.eval.predict import Predictions, predict_dataset
from csc.eval.writer import ResultsWriter, write_predictions

__all__ = ["EvaluationResult", "evaluate_checkpoint", "score_predictions"]


@dataclasses.dataclass
class EvaluationResult:
  """What one evaluation produced, kept in memory as well as on disk."""

  results_path: Path
  predictions_path: Path | None
  per_dataset: dict[str, dict[str, float]]
  aggregate: dict[str, float]

  def summary(self) -> str:
    lines = [f"{'dataset':32s} {'cn2':>10s} {'accuracy':>9s} {'ser':>7s} {'ber':>7s} {'MI':>7s}"]
    for name, metrics in self.per_dataset.items():
      lines.append(
        f"{name:32s} {metrics.get('cn2', float('nan')):10.2e} "
        f"{metrics['accuracy']:9.4f} {metrics['ser']:7.4f} {metrics['ber']:7.4f} "
        f"{metrics['mutual_information_bits']:7.3f}"
      )
    return "\n".join(lines)


def score_predictions(
  predictions: Predictions,
  *,
  num_classes: int,
  num_modes: int = 4,
  bootstrap: int = 1000,
  bootstrap_seed: int = 0,
  temperature: float | None = None,
) -> dict[str, object]:
  """Every metric, from one set of predictions.

  Args:
      temperature: a temperature fitted on the validation split.  When given, the calibration
          metrics are reported twice -- before and after -- because the improvement is the
          interesting quantity and reporting only the scaled version would overstate the model.
  """
  targets = predictions.targets
  predicted = predictions.predictions
  probabilities = predictions.probabilities()

  scalars: dict[str, float | ConfidenceInterval] = {}
  scalars.update(classification_metrics(targets, predicted, predictions.logits, num_classes))
  scalars.update(comms_metrics(targets, predicted, predictions.target_modes, num_modes=num_modes))
  scalars.update(information_metrics(targets, predicted, num_classes))
  scalars.update(calibration_metrics(probabilities, targets))
  scalars.update(selective_metrics(predictions.correct, probabilities))

  if temperature is not None:
    scaled = predictions.probabilities(temperature)
    for name, value in calibration_metrics(scaled, targets).items():
      scalars[f"{name}_scaled"] = value
    scalars["temperature"] = float(temperature)

  if predictions.cn2_pred is not None:
    scalars["cn2_mae"] = float(np.abs(predictions.cn2_pred - predictions.log_cn2).mean())

  # Intervals on the headline numbers only.  A bootstrap of every scalar would be dominated by
  # the ones nobody reads, and the resampling is the expensive part.
  if bootstrap > 0:
    for name in ("accuracy", "ser", "ber", "macro_f1", "mutual_information_bits"):
      scalars[name] = _interval(
        predictions, name, num_classes, num_modes, bootstrap, bootstrap_seed
      )

  return {
    "scalars": scalars,
    "per_class": per_class_scores(targets, predicted, num_classes),
    "per_mode": _per_mode(predictions, num_modes),
    "confusion": confusion_matrix(targets, predicted, num_classes),
    "reliability": reliability_curve(probabilities, targets),
    "risk_coverage": risk_coverage_curve(predictions.correct, probabilities.max(axis=1)),
    "error_hamming": {
      "counts": error_hamming_distribution(predictions.target_modes, predicted, num_modes)
    },
  }


def _per_mode(predictions: Predictions, num_modes: int) -> dict[str, np.ndarray]:
  """Bit error rate, accuracy and detection AUROC for each transmitted mode.

  All three come from the symbol posterior: the hard decisions decode to bits, and the soft score
  is the marginal log-likelihood ratio.  Every run gets all three, because they are properties of
  the channel rather than of a modelling choice about the head.
  """
  scores = {
    "ber": per_mode_bit_error_rate(predictions.target_modes, predictions.predictions, num_modes)
  }
  scores["accuracy"] = 1.0 - scores["ber"]
  llr = mode_marginal_llr(predictions.logits, num_modes)
  scores["auroc"] = per_mode_auroc(predictions.target_modes, llr)
  return scores


def _interval(
  predictions: Predictions,
  name: str,
  num_classes: int,
  num_modes: int,
  n_bootstrap: int,
  seed: int,
) -> ConfidenceInterval:
  targets, predicted = predictions.targets, predictions.predictions
  modes = predictions.target_modes

  def statistic(index: np.ndarray) -> float:
    if name == "accuracy":
      return accuracy(targets[index], predicted[index])
    if name == "ser":
      return 1.0 - accuracy(targets[index], predicted[index])
    if name == "ber":
      from csc.eval.metrics.comms import bit_error_rate

      return bit_error_rate(modes[index], predicted[index], num_modes)
    if name == "macro_f1":
      scores = per_class_scores(targets[index], predicted[index], num_classes)
      present = scores["support"] > 0
      return float(scores["f1"][present].mean())
    if name == "mutual_information_bits":
      from csc.eval.metrics.information import mutual_information_bits

      return mutual_information_bits(targets[index], predicted[index], num_classes)
    raise ValueError(f"no bootstrap statistic for {name!r}")

  return bootstrap_ci(
    statistic, len(predictions), n_bootstrap=n_bootstrap, seed=seed, stratify=targets
  )


def evaluate_checkpoint(
  config: ExperimentConfig,
  model,
  *,
  manifest: DatasetManifest,
  output_dir: str | Path,
  datasets: tuple[str, ...] | None = None,
  stats=None,
  attrs: dict | None = None,
  save_predictions: bool | None = None,
  validation_predictions: Predictions | None = None,
  shuffle_pilots: bool = False,
  shuffle_seed: int = 0,
) -> EvaluationResult:
  """Score a model on every configured dataset and write the results.

  Args:
      model: already restored and in eval mode.
      validation_predictions: predictions on the validation split, used to fit the temperature.
          Fitting it on the test data it is then evaluated on would report a calibration the
          model does not have.
      shuffle_pilots: when True, permute reference pilots across the batch as a null test.
      shuffle_seed: deterministic RNG seed for ``shuffle_pilots``.
  """
  output_dir = Path(output_dir)
  names = datasets if datasets is not None else config.eval.datasets
  if not names:
    raise ValueError("no evaluation datasets configured")

  save = config.eval.save_predictions if save_predictions is None else save_predictions
  num_classes = config.model.num_classes
  num_modes = config.model.num_modes

  temperature = None
  if config.eval.temperature_scaling and validation_predictions is not None:
    temperature = fit_temperature(validation_predictions.logits, validation_predictions.targets)

  by_dataset: dict[str, Predictions] = {}
  scored: dict[str, dict] = {}
  cn2_by_dataset: dict[str, float] = {}
  sample_counts: dict[str, int] = {}
  shard_counts: dict[str, int] = {}

  resolved_shards: dict[str, tuple] = {}
  for name in names:
    try:
      resolved_shards[name] = tuple(resolve_dataset(name, manifest))
    except (KeyError, ValueError) as exc:
      if datasets is not None:
        raise
      print(f"warning: skipping evaluation dataset {name!r}: {exc}", file=sys.stderr)
      continue

  if stats is None and config.data.normalise.needs_dataset_statistics and resolved_shards:
    from csc.data.pipeline import build_source
    from csc.data.stats import compute_stats

    target_res = config.data.array_resolution
    try:
      train_shards = tuple(resolve_dataset(config.data.dataset, manifest))
      stat_source = build_source(
        manifest,
        train_shards,
        memmap_dir=config.data.memmap_dir,
        dataset=config.data.dataset,
      )
    except (KeyError, ValueError, FileNotFoundError):
      seen_paths: set[str] = set()
      pooled_shards = []
      for shard_list in resolved_shards.values():
        for s in shard_list:
          if s.path not in seen_paths:
            seen_paths.add(s.path)
            pooled_shards.append(s)
      stat_source = build_source(manifest, tuple(pooled_shards))

    eff_res = target_res or stat_source.resolution
    stats = compute_stats(
      stat_source,
      observable=config.data.observable,
      resolution=eff_res,
      max_samples=config.data.normalise.stats_samples,
      seed=config.eval.seed,
    )

  for name, shards in resolved_shards.items():
    pipeline = build_pipeline(
      config.data.for_eval(name),
      manifest=manifest,
      shards=shards,
      conditioning=(config.model.conditioning if config.model.requires_conditioning else None),
      seed=config.eval.seed,
      batch_size=config.train.effective_eval_batch_size,
      training=False,
      num_epochs=1,
      stats=stats,
    )
    predictions = predict_dataset(
      model,
      pipeline,
      expected=pipeline.num_samples,
      shuffle_pilots=shuffle_pilots,
      shuffle_seed=shuffle_seed,
    )
    by_dataset[name] = predictions
    scored[name] = score_predictions(
      predictions,
      num_classes=num_classes,
      num_modes=num_modes,
      bootstrap=config.eval.bootstrap,
      bootstrap_seed=config.eval.bootstrap_seed,
      temperature=temperature,
    )
    # Taken from the shards, which record their turbulence level exactly, rather than from
    # ``predictions.log_cn2`` -- that is float32, so a round trip through the log and back
    # moved 4.4e-10 to 4.39999980894612e-10.  Two runs that reached the same level by slightly
    # different routes then disagreed in the seventh digit, and grouping the results by Cn2
    # produced two rows per level where there should be one.
    #
    # The geometric mean matches the log-scale average the metrics use, and reduces to the
    # exact stored value for a single-level dataset, which is the common case.
    levels = np.array([shard.cn2 for shard in shards], dtype=np.float64)
    weights = np.array(
      [shard.n_realizations * shard.num_classes for shard in shards], dtype=np.float64
    )
    cn2_by_dataset[name] = float(np.exp(np.average(np.log(levels), weights=weights)))
    sample_counts[name] = len(predictions)
    shard_counts[name] = len(shards)

  if not scored:
    raise ValueError(
      f"None of the evaluation datasets {names} could be resolved in the manifest."
    )

  evaluated_names = list(scored.keys())
  aggregate = _aggregate(scored, cn2_by_dataset, shard_counts)
  results_path = output_dir / "results.h5"
  with ResultsWriter(results_path, attrs=attrs or {}) as writer:
    writer.write_meta(
      class_labels=class_labels(num_modes),
      mode_pl=np.array([[0, 1], [1, 4], [0, -6], [1, 9]][:num_modes]),
      dataset_names=evaluated_names,
      cn2=np.array([cn2_by_dataset[n] for n in evaluated_names]),
      n_samples=np.array([sample_counts[n] for n in evaluated_names]),
    )
    for name in evaluated_names:
      entry = scored[name]
      writer.write_scalars(name, cn2_by_dataset[name], entry["scalars"])
      writer.write_per_class(name, entry["per_class"])
      writer.write_per_mode(name, entry["per_mode"])
      writer.write_confusion(name, entry["confusion"], row_normalise(entry["confusion"]))
      writer.write_curve("reliability", name, entry["reliability"])
      writer.write_curve("risk_coverage", name, entry["risk_coverage"])
      writer.write_curve("error_hamming", name, entry["error_hamming"])

    writer.write_aggregate(aggregate)

  predictions_path = None
  if save:
    predictions_path = write_predictions(
      output_dir / "predictions.h5", by_dataset, attrs=attrs or {}
    )

  flat = {
    name: {
      **{
        key: (value.value if isinstance(value, ConfidenceInterval) else float(value))
        for key, value in entry["scalars"].items()
      },
      "cn2": cn2_by_dataset[name],
    }
    for name, entry in scored.items()
  }
  return EvaluationResult(
    results_path=results_path,
    predictions_path=predictions_path,
    per_dataset=flat,
    aggregate=aggregate,
  )


def _aggregate(
  scored: dict[str, dict],
  cn2: dict[str, float],
  shard_counts: dict[str, int] | None = None,
) -> dict[str, float]:
  """Metrics computed across turbulence levels rather than within one.

  ``auac`` -- the area under the accuracy-versus-log-Cn2 curve -- summarises the whole robustness
  curve in one number, which is what makes two models comparable without reading a plot.
  ``cn2_at_ser_1e-2`` turns it into a physical claim: the turbulence strength a receiver
  tolerates at a 1% symbol error rate.
  """
  if shard_counts is not None:
    single_level = [n for n in scored if shard_counts.get(n, 1) == 1]
    if len(single_level) >= 2:
      scored = {n: scored[n] for n in single_level}

  if len(scored) < 2:
    return {}

  def value(entry: dict, key: str) -> float:
    item = entry["scalars"][key]
    return item.value if isinstance(item, ConfidenceInterval) else float(item)

  names = sorted(scored, key=lambda n: cn2[n])
  log_cn2 = np.array([np.log10(cn2[n]) for n in names])
  accuracies = np.array([value(scored[n], "accuracy") for n in names])
  errors = np.array([value(scored[n], "ser") for n in names])

  span = log_cn2[-1] - log_cn2[0]
  aggregate = {
    "mean_accuracy": float(accuracies.mean()),
    "worst_accuracy": float(accuracies.min()),
    "auac": float(np.trapezoid(accuracies, log_cn2) / span) if span > 0 else float("nan"),
    # Accuracy lost per decade of turbulence: the slope of the robustness curve.
    "degradation_per_decade": (
      float((accuracies[0] - accuracies[-1]) / span) if span > 0 else float("nan")
    ),
  }
  for threshold in (1e-1, 1e-2):
    aggregate[f"cn2_at_ser_{threshold:g}"] = cn2_at_error_threshold(log_cn2, errors, threshold)
  return aggregate
