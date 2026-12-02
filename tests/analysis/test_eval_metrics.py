"""Tests for the metric catalogue.

The classification metrics are checked against **scikit-learn** rather than against hand-computed
values wherever an equivalent exists.  Golden-value testing against a trusted implementation is
worth far more than asserting our own output: it catches the whole class of "plausible but subtly
wrong" definitions, which is exactly the failure mode a metrics module has.

Where no equivalent exists -- the communications and information metrics, the selective-prediction
curves -- the tests use analytically known cases instead.

This module lives under ``tests/analysis`` because importing scikit-learn pulls pandas, which
cannot share an interpreter with grain on every build; see ``tests/analysis/conftest.py``.  Run it
with ``pytest tests/analysis``.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn import metrics as skm

from csc.alphabet import class_bit_table
from csc.eval.metrics.bootstrap import bootstrap_ci, mcnemar_test
from csc.eval.metrics.calibration import (
  adaptive_expected_calibration_error,
  brier_score,
  expected_calibration_error,
  fit_temperature,
  negative_log_likelihood,
  reliability_curve,
)
from csc.eval.metrics.classification import (
  accuracy,
  balanced_accuracy,
  classification_metrics,
  cohen_kappa,
  confusion_matrix,
  matthews_corrcoef,
  per_class_scores,
  row_normalise,
  top_k_accuracy,
)
from csc.eval.metrics.comms import (
  bit_error_rate,
  cn2_at_error_threshold,
  error_hamming_distribution,
  mode_marginal_llr,
  per_mode_bit_error_rate,
  symbol_error_rate,
)
from csc.eval.metrics.information import (
  conditional_entropy_bits,
  information_metrics,
  mutual_information_bits,
  normalized_mutual_information,
)
from csc.eval.metrics.selective import (
  accuracy_at_coverage,
  area_under_risk_coverage,
  coverage_at_risk,
  excess_area_under_risk_coverage,
  misclassification_auroc,
  risk_coverage_curve,
)

NUM_CLASSES = 15
NUM_MODES = 4


def sample(seed: int, n: int = 400, accuracy_rate: float = 0.6):
  """Targets, predictions and logits with a controllable accuracy."""
  rng = np.random.default_rng(seed)
  targets = rng.integers(0, NUM_CLASSES, n)
  predictions = np.where(rng.random(n) < accuracy_rate, targets, rng.integers(0, NUM_CLASSES, n))
  logits = rng.normal(size=(n, NUM_CLASSES)).astype(np.float32)
  logits[np.arange(n), predictions] += 4.0
  return targets, predictions, logits


# --------------------------------------------------------------------------- against sklearn


@pytest.mark.parametrize("seed", range(6))
def test_accuracy_matches_sklearn(seed: int) -> None:
  targets, predictions, _ = sample(seed)
  assert accuracy(targets, predictions) == pytest.approx(skm.accuracy_score(targets, predictions))


@pytest.mark.parametrize("seed", range(6))
def test_confusion_matrix_matches_sklearn(seed: int) -> None:
  targets, predictions, _ = sample(seed)
  np.testing.assert_array_equal(
    confusion_matrix(targets, predictions, NUM_CLASSES),
    skm.confusion_matrix(targets, predictions, labels=range(NUM_CLASSES)),
  )


@pytest.mark.parametrize("seed", range(6))
def test_per_class_scores_match_sklearn(seed: int) -> None:
  targets, predictions, _ = sample(seed)
  ours = per_class_scores(targets, predictions, NUM_CLASSES)
  labels = list(range(NUM_CLASSES))
  np.testing.assert_allclose(
    ours["precision"],
    skm.precision_score(targets, predictions, labels=labels, average=None, zero_division=0),
  )
  np.testing.assert_allclose(
    ours["recall"],
    skm.recall_score(targets, predictions, labels=labels, average=None, zero_division=0),
  )
  np.testing.assert_allclose(
    ours["f1"],
    skm.f1_score(targets, predictions, labels=labels, average=None, zero_division=0),
  )


@pytest.mark.parametrize("seed", range(6))
def test_balanced_accuracy_matches_sklearn(seed: int) -> None:
  targets, predictions, _ = sample(seed)
  assert balanced_accuracy(targets, predictions, NUM_CLASSES) == pytest.approx(
    skm.balanced_accuracy_score(targets, predictions)
  )


@pytest.mark.parametrize("seed", range(6))
def test_kappa_and_mcc_match_sklearn(seed: int) -> None:
  targets, predictions, _ = sample(seed)
  assert cohen_kappa(targets, predictions, NUM_CLASSES) == pytest.approx(
    skm.cohen_kappa_score(targets, predictions), rel=1e-9
  )
  assert matthews_corrcoef(targets, predictions, NUM_CLASSES) == pytest.approx(
    skm.matthews_corrcoef(targets, predictions), rel=1e-9
  )


@pytest.mark.parametrize("seed", range(4))
def test_macro_and_weighted_f1_match_sklearn(seed: int) -> None:
  targets, predictions, logits = sample(seed)
  ours = classification_metrics(targets, predictions, logits, NUM_CLASSES)
  assert ours["macro_f1"] == pytest.approx(
    skm.f1_score(targets, predictions, average="macro", zero_division=0), rel=1e-9
  )
  assert ours["weighted_f1"] == pytest.approx(
    skm.f1_score(targets, predictions, average="weighted", zero_division=0), rel=1e-9
  )


@pytest.mark.parametrize("k", [1, 2, 3, 5])
def test_top_k_accuracy_matches_sklearn(k: int) -> None:
  targets, _, logits = sample(0)
  assert top_k_accuracy(targets, logits, k) == pytest.approx(
    skm.top_k_accuracy_score(targets, logits, k=k, labels=range(NUM_CLASSES))
  )


def test_micro_f1_equals_accuracy() -> None:
  """For single-label classification the two coincide; reported anyway, since readers expect it."""
  targets, predictions, logits = sample(1)
  ours = classification_metrics(targets, predictions, logits, NUM_CLASSES)
  assert ours["micro_f1"] == pytest.approx(ours["accuracy"])


def test_auroc_matches_sklearn() -> None:
  rng = np.random.default_rng(0)
  correct = rng.random(500) < 0.7
  confidence = np.where(correct, rng.random(500) * 0.5 + 0.5, rng.random(500) * 0.6)
  assert misclassification_auroc(correct, confidence) == pytest.approx(
    skm.roc_auc_score(correct, confidence), rel=1e-9
  )


def test_auroc_handles_ties() -> None:
  """A saturated softmax produces many identical confidences, so ties are the normal case."""
  correct = np.array([True, False, True, False])
  confidence = np.array([0.9, 0.9, 0.9, 0.9])
  assert misclassification_auroc(correct, confidence) == pytest.approx(0.5)


def test_brier_matches_sklearn_for_two_classes() -> None:
  """sklearn only offers the binary form, so the check is restricted to two classes."""
  rng = np.random.default_rng(0)
  targets = rng.integers(0, 2, 300)
  positive = rng.random(300)
  probabilities = np.stack([1 - positive, positive], axis=1)
  # sklearn's binary Brier omits the factor of two the multiclass form carries.
  assert brier_score(probabilities, targets) == pytest.approx(
    2 * skm.brier_score_loss(targets, positive), rel=1e-9
  )


def test_nll_matches_sklearn() -> None:
  targets, _, logits = sample(2)
  probabilities = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
  assert negative_log_likelihood(probabilities, targets) == pytest.approx(
    skm.log_loss(targets, probabilities, labels=range(NUM_CLASSES)), rel=1e-6
  )


def test_normalized_mutual_information_relates_to_sklearn() -> None:
  """sklearn normalises by the mean of the two entropies; ours by the source entropy alone.

  The source entropy is the right denominator for a channel: it answers "what fraction of the
  transmitted information survives?", which is the question a link budget asks.
  """
  targets, predictions, _ = sample(3)
  ours = normalized_mutual_information(targets, predictions, NUM_CLASSES)
  reference = skm.mutual_info_score(targets, predictions) / np.log(2)
  assert mutual_information_bits(targets, predictions, NUM_CLASSES) == pytest.approx(
    reference, rel=1e-9
  )
  assert 0.0 <= ours <= 1.0


# --------------------------------------------------------------------------- known cases


def test_perfect_and_useless_classifiers() -> None:
  targets = np.arange(NUM_CLASSES).repeat(10)
  assert accuracy(targets, targets) == 1.0
  assert matthews_corrcoef(targets, targets, NUM_CLASSES) == pytest.approx(1.0)
  assert cohen_kappa(targets, targets, NUM_CLASSES) == pytest.approx(1.0)

  constant = np.zeros_like(targets)
  assert matthews_corrcoef(targets, constant, NUM_CLASSES) == pytest.approx(0.0)


def test_row_normalise_keeps_empty_rows_at_zero() -> None:
  matrix = np.array([[2, 2], [0, 0]])
  normalised = row_normalise(matrix)
  np.testing.assert_allclose(normalised[0], [0.5, 0.5])
  np.testing.assert_allclose(normalised[1], [0.0, 0.0])
  assert np.isfinite(normalised).all(), "an empty row must not become NaN"


def test_accuracy_rejects_empty_and_mismatched_input() -> None:
  with pytest.raises(ValueError, match="empty array"):
    accuracy(np.array([]), np.array([]))
  with pytest.raises(ValueError, match="shape mismatch"):
    accuracy(np.zeros(3), np.zeros(4))


# --------------------------------------------------------------------------- calibration


def test_ece_hand_computed() -> None:
  """Two samples, one bin: |accuracy - confidence| weighted by bin occupancy."""
  probabilities = np.array([[0.9, 0.1], [0.9, 0.1]])
  targets = np.array([0, 1])  # one right, one wrong -> accuracy 0.5, confidence 0.9
  ece, mce = expected_calibration_error(probabilities, targets, bins=10)
  assert ece == pytest.approx(0.4)
  assert mce == pytest.approx(0.4)


def test_a_perfectly_calibrated_model_has_near_zero_ece() -> None:
  rng = np.random.default_rng(0)
  confidence = rng.uniform(0.5, 1.0, 20000)
  correct = rng.random(20000) < confidence
  probabilities = np.stack([confidence, 1 - confidence], axis=1)
  targets = np.where(correct, 0, 1)
  ece, _ = expected_calibration_error(probabilities, targets, bins=15)
  assert ece < 0.02


def test_reliability_curve_bins_sum_to_the_sample_count() -> None:
  targets, _, logits = sample(4)
  probabilities = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
  curve = reliability_curve(probabilities, targets, bins=15)
  assert curve["bin_count"].sum() == len(targets)
  assert len(curve["bin_accuracy"]) == len(curve["bin_count"])


def test_adaptive_binning_spreads_the_samples_evenly() -> None:
  """Confidences pile up near 1.0, so equal-width bins leave most of the range nearly empty."""
  targets, _, logits = sample(5)
  probabilities = np.exp(logits * 3) / np.exp(logits * 3).sum(axis=1, keepdims=True)
  equal_width = reliability_curve(probabilities, targets, bins=10)["bin_count"]
  equal_mass = reliability_curve(probabilities, targets, bins=10, adaptive=True)["bin_count"]
  assert equal_mass.std() < equal_width.std()
  assert np.isfinite(adaptive_expected_calibration_error(probabilities, targets))


def test_temperature_scaling_improves_calibration_without_changing_accuracy() -> None:
  """It is a monotone rescaling, so it cannot change any prediction -- only the confidence."""
  rng = np.random.default_rng(0)
  targets = rng.integers(0, NUM_CLASSES, 2000)
  logits = rng.normal(size=(2000, NUM_CLASSES))
  logits[np.arange(2000), targets] += 1.5
  logits *= 4.0  # deliberately overconfident

  temperature = fit_temperature(logits, targets)
  assert temperature > 1.0, "an overconfident model needs cooling"

  def probs(scale: float) -> np.ndarray:
    z = logits / scale
    z -= z.max(axis=1, keepdims=True)
    return np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)

  before, _ = expected_calibration_error(probs(1.0), targets)
  after, _ = expected_calibration_error(probs(temperature), targets)
  assert after < before

  np.testing.assert_array_equal(probs(1.0).argmax(1), probs(temperature).argmax(1))


def test_temperature_of_a_well_calibrated_model_is_near_one() -> None:
  rng = np.random.default_rng(1)
  targets = rng.integers(0, NUM_CLASSES, 4000)
  logits = rng.normal(size=(4000, NUM_CLASSES))
  logits[np.arange(4000), targets] += 1.0
  assert fit_temperature(logits, targets) == pytest.approx(1.0, abs=0.25)


# --------------------------------------------------------------------------- selective


def test_risk_coverage_of_a_perfect_ranker() -> None:
  """With every correct prediction ranked first, risk stays zero until the errors begin."""
  correct = np.array([True] * 8 + [False] * 2)
  confidence = np.linspace(1.0, 0.0, 10)
  curve = risk_coverage_curve(correct, confidence)
  assert curve["risk"][7] == pytest.approx(0.0)
  assert curve["risk"][-1] == pytest.approx(0.2)
  assert curve["coverage"][-1] == pytest.approx(1.0)


def test_excess_aurc_is_zero_for_a_perfect_ranker() -> None:
  """eAURC isolates the quality of the confidence ordering from the accuracy of the model."""
  rng = np.random.default_rng(0)
  correct = rng.random(200) < 0.7
  assert excess_area_under_risk_coverage(correct, correct.astype(float)) == pytest.approx(0.0)


def test_a_worse_ranker_has_a_higher_aurc() -> None:
  rng = np.random.default_rng(0)
  correct = rng.random(500) < 0.7
  good = np.where(correct, 0.9, 0.1) + rng.normal(0, 0.05, 500)
  random_order = rng.random(500)
  assert area_under_risk_coverage(correct, good) < area_under_risk_coverage(correct, random_order)


def test_accuracy_improves_as_coverage_falls() -> None:
  """The point of abstaining: answering less means being wrong less often."""
  rng = np.random.default_rng(0)
  correct = rng.random(1000) < 0.6
  confidence = np.where(correct, 0.9, 0.3) + rng.normal(0, 0.08, 1000)
  assert accuracy_at_coverage(correct, confidence, 0.5) > accuracy_at_coverage(
    correct, confidence, 1.0
  )
  assert accuracy_at_coverage(correct, confidence, 1.0) == pytest.approx(correct.mean())


def test_coverage_at_risk_is_zero_when_unreachable() -> None:
  correct = np.zeros(10, dtype=bool)  # never right, so no risk target is attainable
  assert coverage_at_risk(correct, np.linspace(1, 0, 10), 0.01) == 0.0


def test_auroc_is_undefined_when_every_prediction_agrees() -> None:
  """Separation is undefined, not perfect -- reporting 1.0 here would be a lie."""
  assert np.isnan(misclassification_auroc(np.ones(10, bool), np.random.random(10)))


# --------------------------------------------------------------------------- communications


def test_ser_and_ber_differ_for_a_near_miss() -> None:
  """A symbol error that flips one of four modes costs 1.0 in SER but only 0.25 in BER.

  That gap is the whole reason both are reported: it is what a per-mode error-correcting code
  would exploit.
  """
  table = class_bit_table(NUM_MODES)
  targets = np.array([14])  # 1111
  predictions = np.array([6])  # 0111 -- one bit away
  assert int(np.abs(table[14] - table[6]).sum()) == 1
  assert symbol_error_rate(targets, predictions) == pytest.approx(1.0)
  assert bit_error_rate(table[targets], predictions, NUM_MODES) == pytest.approx(0.25)


def test_ber_is_zero_when_every_symbol_is_right() -> None:
  table = class_bit_table(NUM_MODES)
  targets = np.arange(NUM_CLASSES)
  assert bit_error_rate(table[targets], targets, NUM_MODES) == 0.0


def test_per_mode_ber_isolates_a_single_broken_mode() -> None:
  """The physically interesting slice: mode 4 is l=9, the widest ring, so it meets the aperture
  and the absorbing boundary first."""
  table = class_bit_table(NUM_MODES)
  targets = np.arange(NUM_CLASSES)
  # Flip only the last bit of every symbol, by mapping to the symbol differing in that mode.
  flipped = table[targets].copy()
  flipped[:, 3] = 1 - flipped[:, 3]
  lookup = {tuple(row): i for i, row in enumerate(table)}
  predictions = np.array([lookup.get(tuple(row), targets[i]) for i, row in enumerate(flipped)])

  per_mode = per_mode_bit_error_rate(table[targets], predictions, NUM_MODES)
  assert per_mode[3] > per_mode[:3].max(), "the flipped mode must dominate the error"


def test_error_hamming_distribution_sums_to_the_sample_count() -> None:
  targets, predictions, _ = sample(0)
  table = class_bit_table(NUM_MODES)
  distribution = error_hamming_distribution(table[targets], predictions, NUM_MODES)
  assert len(distribution) == NUM_MODES + 1
  assert distribution.sum() == len(targets)
  assert distribution[0] == int((targets == predictions).sum()), "index 0 counts correct symbols"


def test_cn2_threshold_interpolates_log_linearly() -> None:
  """The number that turns an accuracy curve into "this receiver tolerates 3.2x more turbulence"."""
  log_cn2 = np.array([-9.0, -8.0, -7.0])
  error = np.array([0.0, 0.02, 0.5])
  crossing = cn2_at_error_threshold(log_cn2, error, 0.01)
  assert 1e-9 < crossing < 1e-8
  assert crossing == pytest.approx(10**-8.5, rel=1e-6)


def test_cn2_threshold_is_nan_when_never_crossed() -> None:
  assert np.isnan(cn2_at_error_threshold(np.array([-9.0, -8.0]), np.array([0.5, 0.6]), 0.01))


# --------------------------------------------------------------------------- information


def test_mutual_information_endpoints() -> None:
  """log2(15) = 3.907 bits is the ceiling for a 15-symbol uniform source."""
  rng = np.random.default_rng(0)
  targets = rng.integers(0, NUM_CLASSES, 6000)
  perfect = mutual_information_bits(targets, targets, NUM_CLASSES)
  assert perfect == pytest.approx(np.log2(NUM_CLASSES), abs=0.02)
  assert mutual_information_bits(targets, np.zeros_like(targets), NUM_CLASSES) == pytest.approx(0.0)


def test_conditional_entropy_endpoints() -> None:
  rng = np.random.default_rng(0)
  targets = rng.integers(0, NUM_CLASSES, 6000)
  assert conditional_entropy_bits(targets, targets, NUM_CLASSES) == pytest.approx(0.0, abs=1e-9)
  constant = conditional_entropy_bits(targets, np.zeros_like(targets), NUM_CLASSES)
  assert constant == pytest.approx(np.log2(NUM_CLASSES), abs=0.02)


def test_the_information_identity_holds() -> None:
  """``H(Y) = I(Y; Yhat) + H(Y | Yhat)`` -- if this fails, one of the three is wrong."""
  targets, predictions, _ = sample(7)
  metrics = information_metrics(targets, predictions, NUM_CLASSES)
  assert metrics["source_entropy_bits"] == pytest.approx(
    metrics["mutual_information_bits"] + metrics["conditional_entropy_bits"], rel=1e-9
  )


def test_a_permuted_but_deterministic_receiver_still_carries_information() -> None:
  """The reason mutual information is reported alongside accuracy.

  A receiver that is consistently, predictably wrong -- it always calls symbol 3 a 7 -- has zero
  accuracy but delivers every bit a decoder needs.  Accuracy cannot see that.
  """
  rng = np.random.default_rng(0)
  targets = rng.integers(0, NUM_CLASSES, 3000)
  permuted = (targets + 1) % NUM_CLASSES
  assert accuracy(targets, permuted) == 0.0
  assert mutual_information_bits(targets, permuted, NUM_CLASSES) == pytest.approx(
    np.log2(NUM_CLASSES), abs=0.02
  )


# --------------------------------------------------------------------------- bootstrap


def test_bootstrap_interval_brackets_the_point_estimate() -> None:
  targets, predictions, _ = sample(0)
  interval = bootstrap_ci(
    lambda i: accuracy(targets[i], predictions[i]), len(targets), n_bootstrap=300
  )
  assert interval.low <= interval.value <= interval.high
  assert interval.n_bootstrap == 300


def test_a_larger_sample_gives_a_tighter_interval() -> None:
  def width(n: int) -> float:
    rng = np.random.default_rng(0)
    correct = rng.random(n) < 0.7
    interval = bootstrap_ci(lambda i: float(correct[i].mean()), n, n_bootstrap=300)
    return interval.high - interval.low

  assert width(2000) < width(200)


def test_stratified_resampling_preserves_the_class_balance() -> None:
  """The evaluation set is balanced by construction, so an unstratified bootstrap would add
  variance the real test set does not have."""
  targets, predictions, _ = sample(0, n=600)
  plain = bootstrap_ci(
    lambda i: accuracy(targets[i], predictions[i]), len(targets), n_bootstrap=400, seed=0
  )
  stratified = bootstrap_ci(
    lambda i: accuracy(targets[i], predictions[i]),
    len(targets),
    n_bootstrap=400,
    seed=0,
    stratify=targets,
  )
  assert stratified.value == pytest.approx(plain.value)
  assert (stratified.high - stratified.low) <= (plain.high - plain.low) * 1.05


@pytest.mark.slow
def test_bootstrap_intervals_have_roughly_nominal_coverage() -> None:
  """A 95% interval should contain the truth about 95% of the time.

  A statistical test, so the tolerance is wide -- but it catches an interval that is
  systematically too narrow, which is the failure that would make every reported difference look
  significant.
  """
  truth, hits, trials = 0.7, 0, 200
  for seed in range(trials):
    rng = np.random.default_rng(seed)
    correct = rng.random(500) < truth
    interval = bootstrap_ci(
      lambda i, c=correct: float(c[i].mean()), 500, n_bootstrap=200, seed=seed
    )
    hits += interval.low <= truth <= interval.high
  assert 0.88 <= hits / trials <= 1.0, f"coverage was {hits / trials:.2f}"


def test_mcnemar_matches_the_closed_form_chi_square() -> None:
  """Checked against the textbook statistic rather than another library.

  With continuity correction the McNemar statistic is
  ``(|n01 - n10| - 1)**2 / (n01 + n10)`` on one degree of freedom, so the reference is one line of
  scipy.  That is worth more here than a second package: it pins the *definition*, and it keeps
  the dependency list free of anything that drags pandas in behind it.
  """
  from scipy.stats import chi2

  rng = np.random.default_rng(0)
  a = rng.random(600) < 0.75
  b = rng.random(600) < 0.60
  ours = mcnemar_test(a, b, exact=False)

  n01, n10 = ours.only_second, ours.only_first
  statistic = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
  assert ours.p_value == pytest.approx(float(chi2.sf(statistic, 1)), rel=1e-9)


def test_mcnemar_exact_matches_the_binomial_test() -> None:
  """The exact variant is a two-sided binomial test on the discordant pairs, p = 1/2."""
  from scipy.stats import binomtest

  rng = np.random.default_rng(3)
  a = rng.random(60) < 0.7
  b = rng.random(60) < 0.5
  ours = mcnemar_test(a, b, exact=True)

  discordant = ours.only_first + ours.only_second
  expected = binomtest(ours.only_first, discordant, 0.5).pvalue
  assert ours.p_value == pytest.approx(float(expected), rel=1e-9)


def test_mcnemar_uses_only_the_discordant_pairs() -> None:
  """Samples both models get right, or both get wrong, say nothing about which is better."""
  a = np.array([True, True, False, False, True, False])
  b = np.array([True, False, True, False, True, False])
  result = mcnemar_test(a, b)
  assert result.only_first == 1 and result.only_second == 1
  assert result.n_discordant == 2


def test_identical_models_are_indistinguishable() -> None:
  rng = np.random.default_rng(0)
  correct = rng.random(200) < 0.7
  result = mcnemar_test(correct, correct)
  assert result.n_discordant == 0
  assert result.p_value == 1.0


def test_a_clearly_better_model_is_significant() -> None:
  rng = np.random.default_rng(0)
  good = rng.random(1000) < 0.9
  bad = rng.random(1000) < 0.5
  assert mcnemar_test(good, bad).p_value < 1e-10


def test_mcnemar_requires_paired_samples() -> None:
  with pytest.raises(ValueError, match="the same samples"):
    mcnemar_test(np.ones(5, bool), np.ones(6, bool))


def test_exact_test_is_used_for_few_discordant_pairs() -> None:
  """The chi-square approximation is unreliable below ~25 discordant pairs, which with a few
  hundred test samples and two similar models is a real possibility."""
  a = np.array([True] * 98 + [True, False])
  b = np.array([True] * 98 + [False, True])
  result = mcnemar_test(a, b)
  assert result.n_discordant == 2
  assert result.p_value == pytest.approx(1.0)


# --------------------------------------------------------------------------- mode marginals


def test_marginal_llr_matches_the_direct_sum_over_symbols() -> None:
  """The definition, computed the slow explicit way.

  This is what replaced the per-bit head: the bit posterior is a marginal of the symbol
  posterior, so it needs no separate output and no separate loss.
  """
  rng = np.random.default_rng(0)
  logits = rng.normal(size=(7, 15)) * 3.0
  table = class_bit_table(NUM_MODES)

  probabilities = np.exp(logits - logits.max(1, keepdims=True))
  probabilities /= probabilities.sum(1, keepdims=True)

  llr = mode_marginal_llr(logits, NUM_MODES)
  for m in range(NUM_MODES):
    present = probabilities[:, table[:, m] == 1].sum(1)
    expected = np.log(present) - np.log1p(-present)
    np.testing.assert_allclose(llr[:, m], expected, rtol=1e-9, atol=1e-9)


def test_marginal_llr_sign_agrees_with_the_decoded_bits() -> None:
  """A positive LLR must mean the marginal favours the mode being present."""
  rng = np.random.default_rng(1)
  logits = rng.normal(size=(200, 15)) * 4.0
  llr = mode_marginal_llr(logits, NUM_MODES)
  table = class_bit_table(NUM_MODES)

  # Where the marginal is confident, the argmax symbol must carry the same bit.
  decoded = table[logits.argmax(1)]
  confident = np.abs(llr) > 4.0
  assert confident.any()
  assert ((llr > 0) == decoded.astype(bool))[confident].all()


def test_marginal_llr_survives_logits_that_would_overflow() -> None:
  """Row maxima are subtracted; without that a strong prediction gives a NaN bit error rate."""
  logits = np.full((3, 15), -800.0)
  logits[:, 4] = 800.0
  llr = mode_marginal_llr(logits, NUM_MODES)
  assert np.isfinite(llr).all()
  np.testing.assert_array_equal(llr > 0, np.tile(class_bit_table(NUM_MODES)[4] == 1, (3, 1)))


@pytest.mark.parametrize("num_modes", [2, 3, 4, 5])
def test_marginal_llr_works_for_any_alphabet(num_modes: int) -> None:
  rng = np.random.default_rng(2)
  logits = rng.normal(size=(5, 2**num_modes - 1))
  assert mode_marginal_llr(logits, num_modes).shape == (5, num_modes)
