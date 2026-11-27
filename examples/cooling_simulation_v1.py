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
# Laser
# --------------------------------------------------

laser = Laser(
    name="Counter-propagating laser",
    energy_eV=577.350269,
    energy_sigma_eV=0.0001,
    intensity=100.0,
    direction=(0.0, 0.0, -1.0),
)


# --------------------------------------------------
# Interaction and dynamics
# --------------------------------------------------

interaction = LaserIonInteraction(
    ion=ion,
    transition=transition,
    laser=laser,
)

dynamics = IonDynamics(interaction)


# --------------------------------------------------
# Initial conditions
# --------------------------------------------------

beta_initial = np.array([0.0, 0.0, 0.5])

duration = 1e-6
times = np.linspace(0.0, duration, 1000)


# --------------------------------------------------
# Simulation
# --------------------------------------------------

solution = dynamics.simulate(
    beta_initial=beta_initial,
    duration=duration,
    t_eval=times,
)



# --------------------------------------------------
# Extract results
# --------------------------------------------------

positions = solution.y[:3]
betas = solution.y[3:]

beta_magnitude = np.linalg.norm(betas, axis=0)

velocities = betas * 299_792_458.0





fig, axes = plt.subplots(3, 2, figsize=(12, 10))

time_us = solution.t * 1e6

axes[0, 0].plot(time_us, beta_magnitude)
axes[0, 0].set_ylabel(r"$|\beta|$")
axes[0, 0].set_title("Ion velocity")
axes[0, 0].grid()

axes[0, 1].plot(time_us, betas[2])
axes[0, 1].set_ylabel(r"$\beta_z$")
axes[0, 1].set_title("Longitudinal velocity")
axes[0, 1].grid()

axes[1, 0].plot(time_us, detunings)
axes[1, 0].set_ylabel(r"$\Delta E'$ (eV)")
axes[1, 0].set_title("Rest-frame detuning")
axes[1, 0].grid()

axes[1, 1].plot(time_us, scattering_rates)
axes[1, 1].set_ylabel(r"$R_\mathrm{lab}$ (1/s)")
axes[1, 1].set_title("Scattering rate")
axes[1, 1].grid()

axes[2, 0].plot(time_us, saturation_parameters)
axes[2, 0].set_xlabel("Time (µs)")
axes[2, 0].set_ylabel("$s$")
axes[2, 0].set_title("Saturation parameter")
axes[2, 0].grid()

axes[2, 1].plot(time_us, positions[2] * 1e3)
axes[2, 1].set_xlabel("Time (µs)")
axes[2, 1].set_ylabel("$z$ (mm)")
axes[2, 1].set_title("Ion position")
axes[2, 1].grid()

plt.tight_layout()
plt.show()






# Calculate interaction properties along the trajectory.
scattering_rates = np.array([
    interaction.scattering_rate_lab(betas)
    for betas in solution.y[3:].T
])

detunings = np.array([
    interaction.detuning_rest_eV(betas)
    for betas in solution.y[3:].T
])

saturation_parameters = np.array([
    interaction.saturation_parameter(betas)
    for betas in solution.y[3:].T
])




# --------------------------------------------------
# Print final state
# --------------------------------------------------

print(f"Ion: {ion.name}")
print()

print("Initial beta:")
print(beta_initial)

print()
print("Final beta:")
print(betas[:, -1])

print()
print(f"Initial speed: {np.linalg.norm(beta_initial) * 299_792_458.0:.6e} m/s")
print(f"Final speed:   {beta_magnitude[-1] * 299_792_458.0:.6e} m/s")

print()
print("Final position:")
print(positions[:, -1])


# --------------------------------------------------
# Plot
# --------------------------------------------------

fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True)

axes[0].plot(solution.t * 1e6, beta_magnitude)
axes[0].set_ylabel(r"$|\beta|$")
axes[0].set_title("Ion laser cooling")
axes[0].grid()

axes[1].plot(solution.t * 1e6, betas[2])
axes[1].set_ylabel(r"$\beta_z$")
axes[1].grid()

axes[2].plot(solution.t * 1e6, positions[2] * 1e3)
axes[2].set_xlabel("Time (µs)")
axes[2].set_ylabel("$z$ (mm)")
axes[2].grid()

plt.tight_layout()
plt.show()
