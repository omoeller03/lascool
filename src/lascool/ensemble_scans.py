from dataclasses import replace

import numpy as np

from .interaction import LaserIonInteraction
from .ensemble import simulate_ensemble
from .scan_results import EnsembleDetuningScanResult


def scan_ensemble_detuning(
    interaction,
    beta_mean,
    beta_sigma,
    n_ions,
    detuning_range,
    n_detunings=51,
    duration=15e-6,
    n_points=400,
    seed=None,
):
    """
    Scan the laser energy around the resonance energy of the
    mean initial ion velocity.

    Detuning is defined in the laboratory frame:

        delta_E = E_laser - E_laser_resonance

    The same initial ion velocities are used for every scan point.
    """

    if not np.isfinite(beta_mean) or abs(beta_mean) >= 1.0:
        raise ValueError("beta_mean must satisfy |beta_mean| < 1.")

    if not np.isfinite(beta_sigma) or beta_sigma < 0:
        raise ValueError("beta_sigma must be non-negative and finite.")

    if not isinstance(n_ions, (int, np.integer)) or n_ions < 1:
        raise ValueError("n_ions must be a positive integer.")

    if not isinstance(n_detunings, (int, np.integer)) or n_detunings < 2:
        raise ValueError("n_detunings must be at least 2.")

    if len(detuning_range) != 2:
        raise ValueError("detuning_range must contain two values.")

    detuning_min, detuning_max = detuning_range

    if (
        not np.isfinite(detuning_min)
        or not np.isfinite(detuning_max)
        or detuning_min >= detuning_max
    ):
        raise ValueError("Invalid detuning range.")

    # Resonance energy for the mean initial ion velocity.
    beta_reference = np.array([0.0, 0.0, beta_mean])

    doppler = interaction.doppler_factor(beta_reference)

    resonance_energy = (
        interaction.transition.energy_eV / doppler
    )

    detunings = np.linspace(
        detuning_min,
        detuning_max,
        n_detunings,
    )

    laser_energies = resonance_energy + detunings

    if np.any(laser_energies <= 0):
        raise ValueError("Scan contains non-positive laser energies.")

    # Generate one initial ensemble for all scan points.
    rng = np.random.default_rng(seed)

    beta_initial = rng.normal(
        loc=beta_mean,
        scale=beta_sigma,
        size=n_ions,
    )

    if np.any(np.abs(beta_initial) >= 1.0):
        raise ValueError(
            "Initial velocity distribution contains |beta| >= 1."
        )

    initial_mean = float(np.mean(beta_initial))
    initial_sigma = float(np.std(beta_initial))

    final_mean = np.empty(n_detunings)
    final_sigma = np.empty(n_detunings)
    photon_count = np.empty(n_detunings)

    for i, laser_energy in enumerate(laser_energies):

        laser = replace(
            interaction.laser,
            energy_eV=float(laser_energy),
        )

        current_interaction = LaserIonInteraction(
            ion=interaction.ion,
            transition=interaction.transition,
            laser=laser,
        )

        result = simulate_ensemble(
            interaction=current_interaction,
            beta_mean=beta_mean,
            beta_sigma=beta_sigma,
            n_ions=n_ions,
            duration=duration,
            n_points=n_points,
            beta_initial=beta_initial,
        )

        final_mean[i] = result.mean_beta[-1]
        final_sigma[i] = result.sigma_beta[-1]
        photon_count[i] = result.mean_photon_count

        print(
            f"Detuning {i + 1:3d}/{n_detunings}: "
            f"{detunings[i]:+.6f} eV, "
            f"sigma_beta = {final_sigma[i]:.4e}"
        )

    return EnsembleDetuningScanResult(
        detunings_eV=detunings,
        laser_energies_eV=laser_energies,
        initial_mean_beta=initial_mean,
        initial_sigma_beta=initial_sigma,
        final_mean_beta=final_mean,
        final_sigma_beta=final_sigma,
        mean_photon_count=photon_count,
    )
