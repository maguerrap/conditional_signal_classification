"""The analysis half of the suite: tests that check metrics against scikit-learn.

These are grouped in their own directory because scikit-learn is a *test-only* golden reference --
nothing shipped imports it, and nothing in the project uses pandas at all -- and because of one
environment hazard worth naming.  scikit-learn imports pandas on some builds, ``grain`` links
``array_record`` and pandas links ``pyarrow``; on *some* builds the two Arrow copies
conflict and the interpreter segfaults the moment both are loaded, in either import order.  The
conda environment this project ships (``environment.yml``) is not one of them, and neither is a
plain ``pip install -e ".[dev,analysis]"`` -- but Anaconda's *base* environment is, which is worth
knowing before spending an afternoon on a stackless ``Fatal Python error: Segmentation fault``.

So the default ``pytest`` run collects this directory like any other, and the escape hatch, if you
are in an interpreter with the broken pair, is to run the two halves separately::

    pytest --ignore=tests/analysis
    pytest tests/analysis

Nothing here fires automatically.  An earlier version warned whenever grain was already imported,
which on a healthy build is every single run -- and a warning that is always wrong is a warning
people learn to skip past.  The hazard is documented in the README and in this docstring, which is
where someone debugging a stackless segfault will actually look.
"""

from __future__ import annotations
