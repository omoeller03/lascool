
import matplotlib.pyplot as plt

from ..results import SimulationResult


def plot_velocity(
    result: SimulationResult,
    save: str | None = None,
    show: bool = True,
):
    """Plot ion velocity during the simulation."""

    time_us = result.time * 1e6

    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)

    axes[0].plot(time_us, result.beta_magnitude)
    axes[0].set_ylabel(r"$|\beta|$")
    axes[0].set_title("Ion velocity")
    axes[0].grid()

    for i, component in enumerate(("x", "y", "z")):
        axes[1].plot(
            time_us,
            result.beta[i],
            label=fr"$\beta_{component}$",
        )

    axes[1].set_xlabel("Time (µs)")
    axes[1].set_ylabel(r"$\beta$")
    axes[1].grid()
    axes[1].legend()

    fig.tight_layout()

    if save is not None:
        fig.savefig(save, dpi=300, bbox_inches="tight")

    if show:
        plt.show()

    return fig


def plot_position(
    result: SimulationResult,
    save: str | None = None,
    show: bool = True,
):
    """Plot ion position during the simulation."""

    time_us = result.time * 1e6

    fig, ax = plt.subplots(figsize=(9, 5))

    for i, component in enumerate(("x", "y", "z")):
        ax.plot(
            time_us,
            result.position[i] * 1e3,
            label=component,
        )

    ax.set_xlabel("Time (µs)")
    ax.set_ylabel("Position (mm)")
    ax.set_title("Ion trajectory")
    ax.grid()
    ax.legend()

    fig.tight_layout()

    if save is not None:
        fig.savefig(save, dpi=300, bbox_inches="tight")

    if show:
        plt.show()

    return fig
