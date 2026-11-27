
import numpy as np

from .ion import Ion
from .transition import Transition
from .laser import Laser
from .interaction import LaserIonInteraction
from .simulation import simulate_cooling
from .scan_results import CoolingScanResult, CoolingMapResult


def scan_laser_energy(
    ion: Ion,
    transition: Transition,
    beta_initial: np.ndarray,
    laser_intensity: float,
    laser_direction: tuple[float, float, float],
    energy_min: float,
    energy_max: float,
    energy_points: int,
    duration: float,
    energy_sigma_eV: float = 0.0,
    n_time_points: int = 500,
) -> CoolingScanResult:
    """Simulate cooling for a range of laser energies."""

    if energy_points < 2:
        raise ValueError("energy_points must be at least 2.")

    laser_energies = np.linspace(
        energy_min,
        energy_max,
        energy_points,
    )

    final_beta = []
    delta_beta = []
    photon_count = []

    for energy in laser_energies:
        laser = Laser(
            energy_eV=energy,
            intensity=laser_intensity,
            direction=laser_direction,
            energy_sigma_eV=energy_sigma_eV,
        )

        interaction = LaserIonInteraction(
            ion,
            transition,
            laser,
        )

        result = simulate_cooling(
            interaction,
            beta_initial=beta_initial,
            duration=duration,
            n_points=n_time_points,
        )

        final_beta.append(result.final_speed)
        delta_beta.append(result.delta_beta)
        photon_count.append(result.photon_count)

    return CoolingScanResult(
        laser_energies=laser_energies,
        final_beta=np.asarray(final_beta),
        delta_beta=np.asarray(delta_beta),
        photon_count=np.asarray(photon_count),
    )


def scan_cooling_map(
    ion: Ion,
    transition: Transition,
    beta_initial: np.ndarray,
    laser_intensity: float,
    laser_direction: tuple[float, float, float],
    energy_min: float,
    energy_max: float,
    energy_points: int,
    duration: float,
    time_points: int,
    energy_sigma_eV: float = 0.0,
) -> CoolingMapResult:
    """Simulate cooling as a function of laser energy and time."""

    if energy_points < 2:
        raise ValueError("energy_points must be at least 2.")
    if time_points < 2:
        raise ValueError("time_points must be at least 2.")

    laser_energies = np.linspace(
        energy_min,
        energy_max,
        energy_points,
    )

    times = np.linspace(0.0, duration, time_points)

    cooling_map = np.zeros(
        (energy_points, time_points),
    )

    beta_initial_magnitude = np.linalg.norm(beta_initial)

    for i, energy in enumerate(laser_energies):
        print(
            f"\rSimulating {i + 1}/{energy_points}: "
            f"{energy:.6f} eV",
            end="",
            flush=True,
        )

        laser = Laser(
            energy_eV=energy,
            intensity=laser_intensity,
            direction=laser_direction,
            energy_sigma_eV=energy_sigma_eV,
        )

        interaction = LaserIonInteraction(
            ion,
            transition,
            laser,
        )

        result = simulate_cooling(
            interaction,
            beta_initial=beta_initial,
            duration=duration,
            n_points=time_points,
        )

        cooling_map[i, :] = (
            beta_initial_magnitude - result.beta_magnitude
        )

    print("\nSimulation finished.")

    return CoolingMapResult(
        laser_energies=laser_energies,
        time=times,
        cooling_map=cooling_map,
    )
