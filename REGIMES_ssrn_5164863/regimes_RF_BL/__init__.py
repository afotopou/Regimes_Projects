"""
REGIMES Random Forest + Black-Litterman package.

This package contains the Random Forest forecasting,
empirical calibration, Black-Litterman portfolio
construction, portfolio optimization, analysis,
and visualization routines.

Dependencies
------------
This package is intended to be used together with

    regimes_original
    regimes_extension
"""

__version__ = "0.1.0"

# ---------------------------------------------------------------------
# Common utilities
# ---------------------------------------------------------------------

from .tree_rf_common import *


# ---------------------------------------------------------------------
# Random Forest walk-forward forecasting
# ---------------------------------------------------------------------

from .rf_walkforward import *

# ---------------------------------------------------------------------
# Black-Litterman portfolio construction
# ---------------------------------------------------------------------

from .black_litterman import *

# Export every public symbol

__all__ = [
    name
    for name in globals()
    if not name.startswith("_")
]