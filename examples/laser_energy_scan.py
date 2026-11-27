
import numpy as np
import matplotlib.pyplot as plt

from lascool import (
    Ion,
    Transition,
    Laser,
    LaserIonInteraction,
    IonDynamics,
)

from lascool.physics import C


# --------------------------------------------------
# Ion
# --------------------------------------------------

ion = Ion(
    name="Example ion",
    mass_kg=48 * 1.66053906660e-27,
    charge_state=19,
)


# --------------------------------------------------
# Transition
# --------------------------------------------------

transition = Transition(
    name="Example transition",
    energy_eV=1000.0,
    linewidth_eV=0.1,
    saturation_intensity=1e4,
)


# --------------------------------------------------
# Laser parameters
# --------------------------------------------------

laser_intensity = 100.0
laser_energy_sigma = 0.0001
laser_direction = (0.0, 0.0, -1.0)

beta_initial = np.array([0.0, 0.0, 0.5])

# Resonant laser energy for the initial velocity
gamma_initial = 1.0 / np.sqrt(1.0 - np.dot(beta_initial, beta_initial))

doppler_initial = gamma_initial * (1.0 + beta_initial[2])

resonance_energy = transition.energy_eV / doppler_initial

# Scan range: +/- 3 laboratory linewidths
scan_width = 3.0 * transition.linewidth_eV / doppler_initial

laser_energies = np.linspace(
    resonance_energy - scan_width,
    resonance_energy + scan_width,
    41,
)


# --------------------------------------------------
# Simulation parameters
# --------------------------------------------------

duration = 1e-6
times = np.linspace(0.0, duration, 500)


# --------------------------------------------------
# Scan
# --------------------------------------------------

final_betas = []
scattered_photons = []
beta_changes = []

for energy in laser_energies:

    laser = Laser(
        name="Laser energy scan",
        energy_eV=energy,
        energy_sigma_eV=laser_energy_sigma,
        intensity=laser_intensity,
        direction=laser_direction,
    )

    interaction = LaserIonInteraction(
        ion=ion,
        transition=transition,
        laser=laser,
    )

    dynamics = IonDynamics(interaction)

    solution = dynamics.simulate(
        beta_initial=beta_initial,
        duration=duration,
        t_eval=times,
    )

    betas = solution.y[3:]

    beta_magnitude = np.linalg.norm(betas, axis=0)

    # Scattering rate in the laboratory frame
    rates = np.array([
        interaction.scattering_rate_lab(beta)
        for beta in betas.T
    ])

    # Integrated number of scattered photons
    photon_count = np.trapezoid(rates, solution.t)

    final_beta = beta_magnitude[-1]

    final_betas.append(final_beta)
    scattered_photons.append(photon_count)
    beta_changes.append(
        np.linalg.norm(beta_initial) - final_beta
    )


# --------------------------------------------------
# Convert results
# --------------------------------------------------

final_betas = np.array(final_betas)
scattered_photons = np.array(scattered_photons)
beta_changes = np.array(beta_changes)


# --------------------------------------------------
# Print results
# --------------------------------------------------

best_cooling = np.argmax(beta_changes)
most_photons = np.argmax(scattered_photons)

print(f"Initial resonant laser energy: {resonance_energy:.6f} eV")
print()

print("Maximum cooling:")
print(f"  Laser energy: {laser_energies[best_cooling]:.6f} eV")
print(f"  Delta beta:   {beta_changes[best_cooling]:.8e}")
print()

print("Maximum photon scattering:")
print(f"  Laser energy: {laser_energies[most_photons]:.6f} eV")
print(f"  Photons:      {scattered_photons[most_photons]:.2f}")


# --------------------------------------------------
# Plot
# --------------------------------------------------

fig, axes = plt.subplots(3, 1, figsize=(9, 11), sharex=True)

axes[0].plot(laser_energies, final_betas, marker=".")
axes[0].axvline(
    resonance_energy,
    linestyle="--",
    color="black",
    label="Initial resonance",
)
axes[0].set_ylabel(r"Final $|\beta|$")
axes[0].set_title("Final ion velocity")
axes[0].grid()
axes[0].legend()

axes[1].plot(laser_energies, scattered_photons, marker=".")
axes[1].axvline(
    resonance_energy,
    linestyle="--",
    color="black",
)
axes[1].set_ylabel("Scattered photons")
axes[1].set_title("Total photon scattering")
axes[1].grid()

axes[2].plot(laser_energies, beta_changes, marker=".")
axes[2].axvline(
    resonance_energy,
    linestyle="--",
    color="black",
)
axes[2].set_xlabel("Laser energy (eV)")
axes[2].set_ylabel(r"$\Delta |\beta|$")
axes[2].set_title("Cooling efficiency")
axes[2].grid()

plt.tight_layout()
plt.show()
