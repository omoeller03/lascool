
import numpy as np

from .dynamics import IonDynamics
from .interaction import LaserIonInteraction
from .physics import C
from .results import SimulationResult


def simulate_cooling(
    interaction: LaserIonInteraction,
    beta_initial: np.ndarray,
    duration: float,
    position_initial: np.ndarray | None = None,
    n_points: int = 1000,
    method: str = "DOP853",
    rtol: float = 1e-8,
    atol: float = 1e-10,
) -> SimulationResult:
    """
    Simulate the cooling of an ion by a laser.

    Parameters
    ----------
    interaction:
        Laser-ion interaction model.
    beta_initial:
        Initial ion velocity divided by c.
    duration:
        Simulation duration in seconds.
    position_initial:
        Initial position in meters. Defaults to the origin.
    n_points:
        Number of output time points.
    method:
        Integration method passed to scipy.solve_ivp.
    rtol, atol:
        Relative and absolute integration tolerances.

    Returns
    -------
    SimulationResult
        Trajectory and interaction properties.
    """

    if n_points < 2:
        raise ValueError("n_points must be at least 2.")

    times = np.linspace(0.0, duration, n_points)

    dynamics = IonDynamics(interaction)

    solution = dynamics.simulate(
        beta_initial=beta_initial,
        duration=duration,
        position_initial=position_initial,
        t_eval=times,
        method=method,
        rtol=rtol,
        atol=atol,
    )

    # Extract trajectory
    position = solution.y[:3]
    beta = solution.y[3:]

    beta_magnitude = np.linalg.norm(beta, axis=0)
    velocity = C * beta

    # Calculate interaction properties along the trajectory
    detuning = np.array([
        interaction.detuning_rest_eV(b)
        for b in beta.T
    ])

    scattering_rate = np.array([
        interaction.scattering_rate_lab(b)
        for b in beta.T
    ])

    saturation_parameter = np.array([
        interaction.saturation_parameter(b)
        for b in beta.T
    ])

    return SimulationResult(
        time=solution.t,
        position=position,
        beta=beta,
        velocity=velocity,
        beta_magnitude=beta_magnitude,
        detuning_eV=detuning,
        scattering_rate=scattering_rate,
        saturation_parameter=saturation_parameter,
    )
