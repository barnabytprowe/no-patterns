"""
no_patterns/fitting/twodim/constants.py
=======================================

Constant variables defining examples of regression of in two dimensions,
described in the paper "No patterns in regression residuals," illustrating
underspecified, "correctly specified", and overspecified regression of
randomly-generated polynomial surfaces on a regular 2D grid.
"""

# Datapoints per side of coordinate grid
NX = 28
# Extent of coordinate grid
X0X1_MIN = -.85
X0X1_MAX = +.85

# Settings for the ideal model, underspecified, overspecified and highly overspecified
# series model degrees to use as model sets for the ideal model and fitting
FIT_DEGREES = {}
FIT_DEGREES["lo"] = 3  # underspecified model sets
# Real signal (ideal model) degree in the simulations (2D polynomial series), will also
# be used as a model set for regression for each curve family
FIT_DEGREES["true"] = 6
FIT_DEGREES["hi"] = 24  # overspecified model sets
FIT_DEGREES["vhi"] = 48  # added to illustrate more extreme behaviour clearly

# Display names for degrees of the polynomial series model sets used in the regressions
DEGREE_STRS = {"lo": "low", "true": "matching", "hi": "high", "vhi": "very high"}

# Sigma of iid pixel noise
NOISE_SIGMA = 1.
# Per coefficient "signal to noise" in random true pattern, i.e. ratio of standard deviation
# of true curve coefficient values to NOISE_SIGMA
COEFF_SIGNAL_TO_NOISE = 1.


# Regression model/data/residual image plotting settings
FIGSIZE = (6, 5)  # this makes the pcolor plots approximately square
CLIM = [-2.5, 2.5]  # a reasonable balance to show features across the lo->vhi residual plots
CMAP = "Greys_r"
TITLE_SIZE = "x-large"

# Residual histogram plot settings
HIST_RANGE = [-8, 8]
HIST_NBINS = 80
HIST_YLIM = [0, 100]
HIST_LABEL_FONTSIZE = "x-large"
HIST_TICK_FONTSIZE = "x-large"
