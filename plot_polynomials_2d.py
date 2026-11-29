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
    FIGSIZE,
    CLIM,
    CMAP,
    TITLE_SIZE,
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

    design_matrices = {
        _degree_label: no_patterns.fitting.twodim.chebyshev_design_matrix(x0, x1, degree=_deg)
        for _degree_label, _deg in FIT_DEGREES.items()
    }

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

    # Perform too low, matching, too high, and very much too high degree regressions on data
    zflat = zdata.flatten(order="C")
    predictions = {}
    for _degree_label, _design_matrix in design_matrices.items():
        _coeffs = np.linalg.lstsq(_design_matrix, zflat, rcond=None)[0].T
        predictions[_degree_label] = _design_matrix.dot(_coeffs).reshape((NX, NX), order="C")
        output[f"pred_{_degree_label}"] = predictions[_degree_label]  # store in output pickle

    # Calculate and plot residuals
    rlo = zdata - predictions["lo"]
    print(f"Low degree polynomial n_coeffs = {design_matrices['lo'].shape[1]}")
    no_patterns.fitting.twodim.plot_image(
        rlo, "Low degree polynomial residuals", filename=pltdir / f"lo_{tstmp}.png", clim=CLIM
    )
    rtrue = zdata - predictions["true"]
    print(f"Matching degree polynomial n_coeffs = {design_matrices['true'].shape[1]}")
    no_patterns.fitting.twodim.plot_image(
        rtrue,
        "Matching degree polynomial residuals",
        filename=pltdir / f"matching_{tstmp}.png",
        clim=CLIM,
    )
    rhi = zdata - predictions["hi"]
    print(f"High degree polynomial n_coeffs = {design_matrices['hi'].shape[1]}")
    no_patterns.fitting.twodim.plot_image(
        rhi, "High degree polynomial residuals", filename=pltdir / f"hi_{tstmp}.png", clim=CLIM
    )
    rvhi = zdata - predictions["vhi"]
    # Note n_coeffs > NX * NX for this last case
    print(f"Very high degree polynomial n_coeffs = {design_matrices['vhi'].shape[1]}")
    no_patterns.fitting.twodim.plot_image(
        rvhi,
        "Very high degree polynomial residuals",
        filename=pltdir / f"vhi_{tstmp}.png",
        clim=CLIM,
    )
    output["rlo"] = rlo
    output["rtrue"] = rtrue
    output["rhi"] = rhi
    output["rvhi"] = rvhi

    # Save output for further analysis
    outfile = outdir / f"output_{tstmp}.pickle"
    print(f"Saving all results to {outfile}")
    with open(outfile, "wb") as fout:
        pickle.dump(output, fout)
