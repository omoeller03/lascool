
import matplotlib.pyplot as plt

from ..results import SimulationResult


def plot_interaction(
    result: SimulationResult,
    save: str | None = None,
    show: bool = True,
):
    """Plot laser-ion interaction properties during the simulation."""

    time_us = result.time * 1e6

    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)

    axes[0].plot(time_us, result.detuning_eV)
    axes[0].set_ylabel(r"$\Delta E'$ (eV)")
    axes[0].set_title("Rest-frame detuning")
    axes[0].grid()

    axes[1].plot(time_us, result.scattering_rate)
    axes[1].set_ylabel(r"$R_\mathrm{lab}$ (1/s)")
    axes[1].set_title("Photon scattering rate")
    axes[1].grid()

    axes[2].plot(time_us, result.saturation_parameter)
    axes[2].set_xlabel("Time (µs)")
    axes[2].set_ylabel("$s$")
    axes[2].set_title("Saturation parameter")
    axes[2].grid()

    fig.tight_layout()

    if save is not None:
        fig.savefig(save, dpi=300, bbox_inches="tight")

    if show:
        plt.show()

    return fig
