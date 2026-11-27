
import matplotlib.pyplot as plt

from ..scan_results import CoolingScanResult, CoolingMapResult


def plot_cooling_scan(
    result: CoolingScanResult,
    save: str | None = None,
    show: bool = True,
):
    """Plot results of a laser energy scan."""

    fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)

    axes[0].plot(result.laser_energies, result.final_beta)
    axes[0].set_ylabel(r"Final $|\beta|$")
    axes[0].set_title("Final ion velocity")
    axes[0].grid()

    axes[1].plot(result.laser_energies, result.photon_count)
    axes[1].set_ylabel("Scattered photons")
    axes[1].set_title("Total photon scattering")
    axes[1].grid()

    axes[2].plot(result.laser_energies, result.delta_beta)
    axes[2].set_xlabel("Laser energy (eV)")
    axes[2].set_ylabel(r"$\Delta |\beta|$")
    axes[2].set_title("Cooling efficiency")
    axes[2].grid()

    fig.tight_layout()

    if save is not None:
        fig.savefig(save, dpi=300, bbox_inches="tight")

    if show:
        plt.show()

    return fig


def plot_cooling_map(
    result: CoolingMapResult,
    save: str | None = None,
    show: bool = True,
):
    """Plot the two-dimensional cooling map."""

    fig, ax = plt.subplots(figsize=(10, 7))

    mesh = ax.pcolormesh(
        result.laser_energies,
        result.time * 1e6,
        result.cooling_map.T,
        shading="auto",
    )

    colorbar = fig.colorbar(mesh, ax=ax)
    colorbar.set_label(r"$\Delta |\beta|$")

    ax.plot(
        result.best_laser_energy,
        result.best_time * 1e6,
        marker="x",
        markersize=10,
        color="red",
        label="Maximum cooling",
    )

    ax.set_xlabel("Laser energy (eV)")
    ax.set_ylabel("Time (µs)")
    ax.set_title("Laser cooling map")
    ax.legend()

    fig.tight_layout()

    if save is not None:
        fig.savefig(save, dpi=300, bbox_inches="tight")

    if show:
        plt.show()

    return fig
