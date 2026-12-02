"""Conditional classification of Laguerre-Gaussian modes through turbulent media.

Importing this package has no side effects: it does not import JAX, does not touch
``CUDA_VISIBLE_DEVICES``, and does not enumerate devices.  Device and process configuration
belongs exclusively to :mod:`csc.launch` and :mod:`csc.parallel`, which set it in the child
process *before* JAX is imported.  Keeping the library import-clean is what allows a single
sweep process to fan out many differently-configured training jobs, and what lets the offline
analysis tooling run on a laptop with no accelerator.
"""

__version__ = "0.1.0"
