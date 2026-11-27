
import numpy as np
import matplotlib.pyplot as plt

from lascool import (
    Ion,
    Transition,
    Laser,
    LaserIonInteraction,
    IonDynamics,
)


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

gamma_initial = 1.0 / np.sqrt(
    1.0 - np.dot(beta_initial, beta_initial)
)

doppler_initial = gamma_initial * (1.0 + beta_initial[2])

resonance_energy = transition.energy_eV / doppler_initial


# --------------------------------------------------
# Scan parameters
# --------------------------------------------------

energy_range = 1.0  # eV around initial resonance
n_energies = 81

laser_energies = np.linspace(
    resonance_energy - energy_range,
    resonance_energy + energy_range,
    n_energies,
)

duration = 5e-6
n_times = 400

times = np.linspace(0.0, duration, n_times)


# --------------------------------------------------
# Cooling map
# --------------------------------------------------

cooling_map = np.zeros((n_energies, n_times))

for i, energy in enumerate(laser_energies):

    print(
        f"\rSimulating {i + 1}/{n_energies}: "
        f"{energy:.6f} eV",
        end="",
        flush=True,
    )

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

    cooling_map[i, :] = (
        np.linalg.norm(beta_initial) - beta_magnitude
    )

print("\nSimulation finished.")


# --------------------------------------------------
# Find maximum cooling
# --------------------------------------------------

max_index = np.unravel_index(
    np.argmax(cooling_map),
    cooling_map.shape,
)

best_energy = laser_energies[max_index[0]]
best_time = times[max_index[1]]
max_cooling = cooling_map[max_index]


print()
print("Maximum cooling:")
print(f"  Laser energy: {best_energy:.6f} eV")
print(f"  Time:         {best_time * 1e6:.3f} µs")
print(f"  Delta beta:   {max_cooling:.8e}")


# --------------------------------------------------
# Plot 2D cooling map
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 7))

mesh = ax.pcolormesh(
    laser_energies,
    times * 1e6,
    cooling_map.T,
    shading="auto",
)

colorbar = fig.colorbar(mesh, ax=ax)
colorbar.set_label(r"$\Delta |\beta|$")

ax.axvline(
    resonance_energy,
    linestyle="--",
    color="white",
    label="Initial resonance",
)

ax.plot(
    best_energy,
    best_time * 1e6,
    marker="x",
    markersize=10,
    color="red",
    label="Maximum cooling",
)

ax.set_xlabel("Laser energy (eV)")
ax.set_ylabel("Simulation time (µs)")
ax.set_title("Laser cooling: energy and time dependence")

ax.legend()
plt.tight_layout()
plt.show()
