# Legacy code

The original implementation, superseded by the `csc` package. Kept, not deleted, for three
reasons — and only those three. Nothing here is imported by `csc/`, and
`tests/test_no_legacy_imports.py` enforces that.

## Why it is still here

**1. It is the numerical reference.** The rebuilt CNN reproduces `legacy/src/models/cnn.py` layer
for layer — 169,015 parameters, checked in `test_cnn_matches_the_legacy_parameter_count`. That test
covers the *shape* of the equivalence; the numerical half needs Equinox installed, and needs this
code to compare against.

**2. It documents the physics.** `legacy/pre_processing/data_generation.py` is where the
Laguerre-Gaussian construction came from, and `csc/generate/lg.py` is a deliberate verbatim port of
its formulae. When the two disagree, this file is the authority on what the dataset *was*.

**3. It is the evidence for several bug reports.** The rebuild's regression tests name specific
defects, and a reader who wants to check the claim should be able to read the original:

| Defect | Where to look | Fixed by |
|---|---|---|
| PRNG key never split, so the dropout mask was frozen for the whole run | `src/training/train_cnn.py:95` | `test_dropout_mask_advances_between_train_steps` |
| Coarsening pooled then interpolated back, leaving the array the same size | `pre_processing/coarsen_data.py` | `test_coarsening_actually_reduces_the_array` |
| One medium seed shared by all 15 classes of a realization | `pre_processing/data_generation.py` | `test_every_class_gets_its_own_medium` |
| Turbulence volume rebuilt on every z-step (~100x the work) | `pre_processing/data_generation.py:145` | `test_the_volume_is_built_once_per_solve` |
| `CUDA_VISIBLE_DEVICES = "1"` hardcoded in six files | `pre_processing/data_generation.py:4` and `src/training/*` | `test_devices_are_named_in_the_child_environment` |
| ShuffleNet block sized a norm by the input width while applying it to `out // 2` | `src/models/shufflenet.py` | `test_shufflenet_supports_non_doubling_widths` |

## What it does not do

It does not run. The imports, paths and hardcoded device selection are all as they were, and
nothing here has been maintained since the rebuild. Treat it as a document.

To reproduce the original numbers, check out the commit before the rebuild branch rather than
trying to run these files against the current environment.
