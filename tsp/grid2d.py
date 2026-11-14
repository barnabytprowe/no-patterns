"""
no_patterns/tsp/grid2d.py
=========================

Exploring (approximate) Traveling Salesman Problem (TSP) solutions in two
dimensional grids, for the paper "No patterns in regression residuals".
"""

import fast_tsp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tsp.utils import distance_matrix, plot_path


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
    ax = plot_path(xy, tour, title="fast-tsp")
    plt.show()
    ax = plot_path(xy[:, ::-1][::-1], tour, title="fast-tsp")
    plt.show()
    ax = plot_path(xy[::-1, :], tour, title="fast-tsp")
    plt.show()
    ax = plot_path(xy[::-1, ::-1][::-1], tour, title="fast-tsp")
    plt.show()
