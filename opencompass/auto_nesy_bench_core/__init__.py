"""Pinned auto-nesy-bench parsing, correction and model-counting engine.

The modules in this package are a faithful port of the formula-level engine of
``unitn-sml/auto-nesy-bench-code`` at commit
``518b0d4f80dfd7690f17a6bd59df476f59f0e3c5`` (BSD-3-Clause).  They are kept
inside the OpenCompass dataset integration so benchmark semantics stay
independent from the shared framework runtime.  The upstream copyright notice,
conditions and disclaimer are retained in ``LICENSE`` beside this package.
"""

from .statistics import CorrectionStatus, Statistics  # noqa: F401
