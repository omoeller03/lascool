
import numpy as np
import matplotlib.pyplot as plt


def plot_ensemble_statistics(result, save=None, show=True):
    """
    Plot mean beta and beta standard deviation versus time.
    """

    time_us = result.time * 1e6

    fig, axes = plt.subplots(
        2, 1,
        figsize=(9, 8),
        sharex=True,
    )

    axes[0].plot(time_us, result.mean_beta)
    axes[0].set_ylabel(r"Mean $\langle\beta_z\rangle$")
    axes[0].grid(True)

    axes[1].plot(time_us, result.sigma_beta)
    axes[1].set_xlabel("Time (µs)")
    axes[1].set_ylabel(r"Standard deviation $\sigma_\beta$")
    axes[1].grid(True)

    fig.tight_layout()

    if save is not None:
        fig.savefig(save, dpi=200, bbox_inches="tight")

    if show:
        plt.show()

    return fig


def plot_ensemble_distribution(
    result,
    bins=100,
    coordinate="beta",
    density=False,
    save=None,
    show=True,
):
    """
    Plot the time evolution of the longitudinal velocity distribution.

    coordinate:
        "beta":      absolute longitudinal beta
        "delta_beta": beta relative to the initial ensemble mean

    density:
        If False, show ion counts per bin.
        If True, show normalized probability density.
    """

    if coordinate == "beta":
        values = result.beta
        xlabel = r"Longitudinal velocity $\beta_z$"

    elif coordinate == "delta_beta":
        beta_reference = np.mean(result.beta_initial)
        values = result.beta - beta_reference
        xlabel = r"$\Delta\beta = \beta_z(t)-\langle\beta_z(0)\rangle$"

    else:
        raise ValueError(
            "coordinate must be 'beta' or 'delta_beta'."
        )

    if bins < 1:
        raise ValueError("bins must be at least 1.")

    # Use identical bin edges at every time point.
    bin_edges = np.histogram_bin_edges(
        values.ravel(),
        bins=bins,
    )

    histogram = np.empty(
        (len(result.time), bins),
        dtype=float,
    )

    for j in range(len(result.time)):
        histogram[j], _ = np.histogram(
            values[:, j],
            bins=bin_edges,
            density=density,
        )




    # Calculate time bin edges from the time coordinates.
    time_edges = np.empty(len(result.time) + 1)
    time_edges[1:-1] = 0.5 * (
        result.time[:-1] + result.time[1:]
    )
    time_edges[0] = result.time[0] - 0.5 * (
        result.time[1] - result.time[0]
    )
    time_edges[-1] = result.time[-1] + 0.5 * (
        result.time[-1] - result.time[-2]
    )

    fig, ax = plt.subplots(figsize=(10, 7))

    mesh = ax.pcolormesh(
        bin_edges,
        time_edges * 1e6,
        histogram,
        shading="auto",
    )

    colorbar = fig.colorbar(mesh, ax=ax)

    if density:
        colorbar.set_label("Probability density")
    else:
        colorbar.set_label("Number of ions")

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Time (µs)")
    ax.set_title("Evolution of the ion velocity distribution")

    fig.tight_layout()

    if save is not None:
        fig.savefig(save, dpi=200, bbox_inches="tight")

    if show:
        plt.show()

    return fig





    """
    fig, ax = plt.subplots(figsize=(10, 7))

    mesh = ax.pcolormesh(
        bin_edges,
        result.time * 1e6,
        histogram,
        shading="auto",
    )

    colorbar = fig.colorbar(mesh, ax=ax)

    if density:
        colorbar.set_label("Probability density")
    else:
        colorbar.set_label("Number of ions")

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Time (µs)")
    ax.set_title("Evolution of the ion velocity distribution")

    fig.tight_layout()

    if save is not None:
        fig.savefig(save, dpi=200, bbox_inches="tight")

    if show:
        plt.show()

    return fig
    """





def plot_ensemble_initial_final(
    result,
    bins=100,
    density=True,
    save=None,
    show=True,
):
    """
    Compare the initial and final longitudinal velocity distributions.
    """

    beta_initial = result.beta_initial
    beta_final = result.beta[:, -1]

    mean_initial = np.mean(beta_initial)
    mean_final = np.mean(beta_final)

    sigma_initial = np.std(beta_initial)
    sigma_final = np.std(beta_final)

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.hist(
        beta_initial,
        bins=bins,
        density=density,
        histtype="step",
        linewidth=1.8,
        label=(
            rf"Initial: $\langle\beta\rangle={mean_initial:.6f}$, "
            rf"$\sigma_\beta={sigma_initial:.2e}$"
        ),
    )

    ax.hist(
        beta_final,
        bins=bins,
        density=density,
        histtype="step",
        linewidth=1.8,
        label=(
            rf"Final: $\langle\beta\rangle={mean_final:.6f}$, "
            rf"$\sigma_\beta={sigma_final:.2e}$"
        ),
    )

    ax.set_yscale("log")

    ax.set_xlabel(r"Longitudinal velocity $\beta_z$")
    ax.set_ylabel("Probability density" if density else "Number of ions")
    ax.set_title("Velocity distribution before and after laser cooling")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    if save is not None:
        fig.savefig(save, dpi=200, bbox_inches="tight")

    if show:
        plt.show()

    return fig





def plot_ensemble_detuning_scan(
    result,
    save=None,
    show=True,
):
    fig, axes = plt.subplots(
        3, 1,
        figsize=(9, 11),
        sharex=True,
    )

    detuning = result.detunings_eV

    axes[0].plot(
        detuning,
        result.final_sigma_beta,
        marker="o",
    )
    axes[0].axhline(
        result.initial_sigma_beta,
        linestyle="--",
        label="Initial",
    )
    axes[0].set_ylabel(r"Final $\sigma_\beta$")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(
        detuning,
        result.mean_delta_beta,
        marker="o",
    )
    axes[1].set_ylabel(r"$\Delta\langle\beta\rangle$")
    axes[1].grid(True)

    axes[2].plot(
        detuning,
        result.mean_photon_count,
        marker="o",
    )
    axes[2].set_xlabel(
        r"Laser detuning $\Delta E_L$ (eV)"
    )
    axes[2].set_ylabel("Mean photon count")
    axes[2].grid(True)

    fig.suptitle("Ensemble laser-detuning scan")
    fig.tight_layout()

    if save is not None:
        fig.savefig(save, dpi=200, bbox_inches="tight")

    if show:
        plt.show()

    return fig













