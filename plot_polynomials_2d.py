"""
no_patterns/fitting/polynomials_2d.py
=====================================

Examples of regression of in two dimensions, described in the paper "No
patterns in regression residuals," illustrating underspecified, "correctly
specified", and overspecified regression of randomly-generated polynomial
surfaces on a regular 2D grid.

Saves output from each simulated regression into a uniquely timestamped
subfolder of ./plots/polynomials_2d/.
"""

import os
import pathlib
import pickle

import numpy as np
import pandas as pd

import no_patterns.fitting.twodim
from no_patterns.fitting.twodim.constants import (
    NX,
    X0X1_MIN,
    X0X1_MAX,
    NOISE_SIGMA,
    COEFF_SIGNAL_TO_NOISE,
    FIT_DEGREES,
    DEGREE_STRS,
    HIST_YLIM,
)


# Output folder structure
PLOTDIR = pathlib.Path(".") / "plots" / "fitting" / "twodim"
DATADIR = pathlib.Path(".") / "data" / "fitting" / "twodim"


if __name__ == "__main__":

    # Current timestamp used as output subfolder name
    tstmp = pd.Timestamp.now().isoformat().replace(":", "")
    # Build output folders
    outdir = pathlib.Path(DATADIR) / tstmp
    pltdir = pathlib.Path(PLOTDIR) / tstmp
    for _dir in (outdir, pltdir):
        _dir.mkdir(parents=True, exist_ok=True)

    # Output dict - will be pickled
    output = {}

    # Prepare two independent variables on a grid
    x0, x1 = no_patterns.fitting.twodim.square_grid(
        xmin=X0X1_MIN, xmax=X0X1_MAX, nx=NX, endpoint=True, flatten_order="C"
    )
    # Build design matrices
    design_matrices = {
        _degree_label: no_patterns.fitting.twodim.chebyshev_design_matrix(x0, x1, degree=_deg)
        for _degree_label, _deg in FIT_DEGREES.items()
    }

    # Set numpy rng used in residual shuffling
    rng = np.random.default_rng()

    # Build the true / ideal 2D contour, plot and save
    ctrue = COEFF_SIGNAL_TO_NOISE * NOISE_SIGMA * np.random.randn(design_matrices["true"].shape[-1])
    ztrue = (np.matmul(design_matrices["true"], ctrue)).reshape((NX, NX), order="C")
    no_patterns.fitting.twodim.plot_image(
        ztrue, "Ideal model", filename=pltdir / f"ideal_{tstmp}.png", clim=None, show=True
    )
    output["ctrue"] = ctrue
    output["ztrue"] = ztrue

    # Add the random noise to generate the dataset, plot and save
    zdata = ztrue + NOISE_SIGMA * np.random.randn(*ztrue.shape)
    no_patterns.fitting.twodim.plot_image(
        zdata, "Data", filename=pltdir / f"data_{tstmp}.png", clim=None, show=True
    )
    output["zdata"] = zdata

    # Calculate mean square error, reported below
    mse = ((output["zdata"] - output["ztrue"]).flatten()**2).mean()

    # Perform too low, matching, too high, and very much too high degree regressions on data
    zflat = zdata.flatten(order="C")
    for _degree, _design_matrix in design_matrices.items():
        _coeffs = np.linalg.lstsq(_design_matrix, zflat, rcond=None)[0].T
        _pred = _design_matrix.dot(_coeffs).reshape((NX, NX), order="C")
        output[f"pred_{_degree}"] = _pred  # store prediction in output pickle

        # plot prediction, residuals and shuffled residuals
        print(
            f"{DEGREE_STRS[_degree].capitalize()} degree polynomial: "
            f"n_coeffs = {design_matrices[_degree].shape[1]}"
        )
        no_patterns.fitting.twodim.plot_image(
            _pred,
            title=f"{DEGREE_STRS[_degree].capitalize()} degree polynomial prediction",
            filename=pltdir / f"{_degree}_prediction_{tstmp}.png",
            clim=None,
        )
        _res = zdata - _pred
        no_patterns.fitting.twodim.plot_image(
            _res,
            f"{DEGREE_STRS[_degree].capitalize()} degree polynomial residuals",
            filename=pltdir / f"{_degree}_residuals_{tstmp}.png",
        )
        output[f"r{_degree}"] = _res
        # re-order residuals using rng.shuffle and plot
        _res_flat = _res.flatten(order="C")
        rng.shuffle(_res_flat)
        _res_shuffled = _res_flat.reshape(_res.shape, order="C")
        no_patterns.fitting.twodim.plot_image(
            _res_shuffled,
            title=f"Shuffled {DEGREE_STRS[_degree]} degree polynomial residuals",
            filename=pltdir / f"{_degree}_shuffled_{tstmp}.png",
        )

        # plot residual histogram
        no_patterns.fitting.twodim.plot_residual_hist(
            _res,
            title=f"Histogram: {DEGREE_STRS[_degree]} degree polynomial residuals",
            filename=pltdir / f"hist_{_degree}_{tstmp}.png",
            ylim=HIST_YLIM if _degree != "vhi" else (None, None)
        )
        _msr = (_res_flat**2).mean()
        print(f"{_degree} mean square residual, error = {_msr}, {mse}")

    # Save output for further analysis
    outfile = outdir / f"output_{tstmp}.pickle"
    print(f"Saving all results to {outfile}")
    with open(outfile, "wb") as fout:
        pickle.dump(output, fout)
