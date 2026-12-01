from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


COLORS = {"numerical": "#202020", "NO epoch 1": "#D55E00",
          "NO epoch 100": "#0072B2", "NO epoch 999": "#009E73",
          "NO best": "#0072B2", "ref10": "#CC79A7"}


def export(fig, path, pdf=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for ax in fig.axes:
        if ax.get_title():
            raise ValueError("Figures must not contain titles")
    for extension in (["png", "svg", "pdf"] if pdf else ["png", "svg"]):
        fig.savefig(str(path)+"."+extension, dpi=300, bbox_inches="tight")
    plt.close(fig)


def state_l2_figure(time, series, mse=None):
    fig, ax = plt.subplots(figsize=(7.2, 4.5), constrained_layout=True)
    styles = {"numerical": "-", "NO epoch 1": "--", "NO epoch 100": "-.",
              "NO epoch 999": ":", "ref10": (0, (5, 2))}
    for name, values in series.items():
        values = np.asarray(values, dtype=float)
        if values.shape != np.asarray(time).shape or not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("State norms must be finite, nonnegative, and share the time axis")
        label = name
        if mse is not None and name in mse:
            error = float(mse[name])
            if not np.isfinite(error) or error < 0:
                raise ValueError("MSE must be finite and nonnegative")
            label += f" (MSE={error:.2e})"
        ax.semilogy(time, np.ma.masked_less_equal(values, 0), label=label,
                    color=COLORS.get(name), linestyle=styles.get(name, "-"), linewidth=1.65)
    ax.set(xlabel="Time (s)", ylabel=r"$\|w(t,\cdot)\|_{L^2}$", xlim=(time[0], time[-1]))
    ax.grid(True, which="major", alpha=.22)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    return fig


def interval_histogram_figure(series):
    fig, axes = plt.subplots(len(series), 1, figsize=(7.2, 6.6), sharex=True,
                             sharey=True, constrained_layout=True, squeeze=False)
    reference_edges = None
    for ax, (name, rows) in zip(axes.flat, series.items()):
        rows = sorted(rows, key=lambda row: float(row["left_seconds"]))
        left = np.array([float(r["left_seconds"]) for r in rows])
        right = np.array([float(r["right_seconds"]) for r in rows])
        width = np.array([float(r["bin_width_seconds"]) for r in rows])
        density = np.array([float(r["probability_density_per_second"]) for r in rows])
        counts = np.array([int(r["count"]) for r in rows])
        if (not len(rows) or np.any(width <= 0) or np.any(left <= 0)
                or not np.isfinite(density).all() or np.any(density < 0) or np.any(counts < 0)
                or not np.allclose(width, right-left, rtol=1e-12, atol=0)
                or not np.allclose(right[:-1], left[1:], rtol=1e-12, atol=0)):
            raise ValueError("Invalid histogram edges or density")
        edges = np.r_[left, right[-1]]
        if reference_edges is not None and not np.array_equal(edges, reference_edges):
            raise ValueError("Methods must share the same histogram bins")
        reference_edges = edges
        count = counts.sum()
        if not np.isclose(np.dot(width, density), 1. if count else 0., rtol=1e-12, atol=1e-12):
            raise ValueError("Histogram density must integrate to one")
        if count and not np.allclose(density, counts/(count*width), rtol=1e-12, atol=1e-12):
            raise ValueError("Histogram density does not match the saved counts")
        color = COLORS.get(name, "#0072B2")
        ax.bar(left, density, width=width, align="edge", color=color, alpha=.65,
               edgecolor=color, linewidth=.45, label=name)
        ax.set(xscale="log", ylabel=r"Density ($\mathrm{s}^{-1}$)", ylim=(0, None),
               xlim=(edges[0], edges[-1]))
        ax.grid(True, axis="y", alpha=.2)
        ax.legend(frameon=False, loc="upper right")
    axes[-1, 0].set_xlabel("Inter-event time (s)")
    return fig
