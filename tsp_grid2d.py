"""
no_patterns/tsp_grid2d.py
=========================

Exploring (approximate) Traveling Salesman Problem (TSP) solutions in two
dimensional grids, for the paper "No patterns in regression residuals".
"""

import fast_tsp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from no_patterns.tsp.utils import distance_matrix, plot_path, xy_rot90


# Grid size - should match NX in ../fitting/polynomials_2d.py
GRIDNX = 28


if __name__ == "__main__":

    # C-style, row major (although inverted column axis)
    xy = np.asarray([(i, j) for i in range(GRIDNX) for j in range(GRIDNX)])
    dm = distance_matrix(xy)
    dmint = (dm * np.iinfo(np.uint16).max / dm.max()).round().astype(np.uint16)
    tour = fast_tsp.find_tour(
        dmint, duration_seconds=1, max_threads=1, candidates='auto', stop_when_converged=True
    )
    # Plot four rotations
    ax = plot_path(xy, tour, title="Example TSP solution")
    plt.show()
    ax = plot_path(xy_rot90(xy, 1), tour, title=r"Example TSP solution (rotated $90^{\circ}$)")
    plt.show()
    ax = plot_path(xy_rot90(xy, 2), tour, title=r"Example TSP solution (rotated $180^{\circ}$)")
    plt.show()
    ax = plot_path(xy_rot90(xy, 3), tour, title=r"Example TSP solution (rotated $270^{\circ}$)")
    plt.show()
