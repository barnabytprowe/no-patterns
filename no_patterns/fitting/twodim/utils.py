"""
no_patterns/fitting/twodim/utils.py
===================================

Utility functions for simulations of regression in two dimensions described in
the paper "No patterns in regression residuals," illustrating underspecified,
"correctly specified", and overspecified regression of randomly-generated
polynomial surfaces on a regular 2D grid.
"""

import matplotlib.pyplot as plt
import numpy as np

from no_patterns.fitting.twodim.constants import (
    FIGSIZE,
    CLIM,
    CMAP,
    TITLE_SIZE,
    HIST_NBINS,
    HIST_RANGE,
    HIST_YLIM,
    TITLE_SIZE,
    HIST_LABEL_FONTSIZE,
    HIST_TICK_FONTSIZE,
)


def plot_image(
    data,
    title,
    filename=None,
    figsize=FIGSIZE,
    clim=CLIM,
    cmap=CMAP,
    title_size=TITLE_SIZE,
    tick_stride=7,
    show=True,
):
    """Convenience function for images of data, residuals etc. from regression on
    a grid in two dimensions
    """

    fig = plt.figure(figsize=figsize)
    plt.title(title, size=title_size)
    plt.pcolor(data, cmap=cmap)
    if clim is not None:
        plt.clim(clim)
    plt.colorbar()

    # Ensure integer ticks
    xticks = np.linspace(
        0, data.shape[0], num=1 + data.shape[0]//tick_stride, endpoint=True, dtype=int
    )
    yticks = np.linspace(
        0, data.shape[1], num=1 + data.shape[1]//tick_stride, endpoint=True, dtype=int
    )
    plt.xticks(xticks)
    plt.yticks(yticks)
    plt.tight_layout()

    if filename is not None:
        print(f"Saving to {filename}")
        plt.savefig(filename)
    if show:
        plt.show()
    plt.close(fig)
    return


def plot_residual_hist(
    residuals,
    title,
    filename=None,
    figsize=FIGSIZE,
    bins=HIST_NBINS,
    range=HIST_RANGE,
    ylim=HIST_YLIM,
    title_size=TITLE_SIZE,
    label_fontsize=HIST_LABEL_FONTSIZE,
    tick_fontsize=HIST_TICK_FONTSIZE,
    show=True,
):
    """Convenience function for historgrams of residuals from regression"""

    fig = plt.figure(figsize=figsize)
    resf = residuals.flatten()
    msr = (resf**2).mean()
    plt.hist(resf, bins=bins, range=range, color="Gray")
    plt.ylim(*ylim)
    plt.ylabel("Counts", fontsize=label_fontsize)
    plt.xlabel("Residual value", fontsize=label_fontsize)
    plt.xticks(fontsize=tick_fontsize)
    plt.yticks(fontsize=tick_fontsize)
    plt.grid()
    plt.title(title, size=title_size)
    plt.figtext(x=.65, y=.8, s=(r"RSS$/N$ = "+f"{msr:5.3f}"), fontsize="xx-large")
    plt.tight_layout()
    if filename is not None:
        print(f"Saving to {filename}")
        plt.savefig(filename)
    if show:
        plt.show()
    plt.close(fig)
    return
