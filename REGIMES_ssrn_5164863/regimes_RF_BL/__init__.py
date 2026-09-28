"""
REGIMES Random Forest + Black-Litterman package.

This package contains the Random Forest forecasting,
generalized equilibrium/covariance forecasting pipeline,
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
# Generalized Random Forest walk-forward forecasting
#
# Uses externally constructed equilibrium/covariance inputs. Public
# functions in this module use the ``_gen`` suffix so the generalized
# and original RF pipelines can be imported together safely.
# ---------------------------------------------------------------------

from .rf_walkforward_gen import *


# ---------------------------------------------------------------------
# Black-Litterman portfolio construction
# ---------------------------------------------------------------------

from .black_litterman import *


# ---------------------------------------------------------------------
# Generalized Black-Litterman portfolio construction
#
# Uses externally constructed equilibrium/covariance inputs. Public
# functions requiring the generalized architecture use the ``_gen``
# suffix so the generalized and original BL pipelines can coexist.
# ---------------------------------------------------------------------

from .black_litterman_gen import *



# Export every public symbol

__all__ = [
    name
    for name in globals()
    if not name.startswith("_")
]