import numpy as np
import matplotlib.pyplot as plt

from lascool import Ion, Transition, Laser, LaserIonInteraction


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
# Interaction
# --------------------------------------------------

interaction = LaserIonInteraction(
    ion=ion,
    transition=transition,
    laser=laser,
)


# --------------------------------------------------
# Calculate resonance
# --------------------------------------------------

beta_center = 0.5

beta_vector = np.array([0.0, 0.0, beta_center])

print(f"Ion: {ion.name}")
print(f"Transition: {transition.energy_eV:.3f} eV")
print(f"Laser energy: {laser.energy_eV:.6f} eV")
print()

print(
    "Rest-frame laser energy:",
    f"{interaction.laser_energy_rest_eV(beta_vector):.6f} eV",
)

print(
    "Detuning:",
    f"{interaction.detuning_eV(beta_vector):.6e} eV",
)

print(
    "Scattering rate (lab):",
    f"{interaction.scattering_rate_lab(beta_vector):.6e} 1/s",
)


# --------------------------------------------------
# Scan beta
# --------------------------------------------------

betas = np.linspace(0.45, 0.55, 1000)

weights = []
rates = []

for beta in betas:
    velocity = np.array([0.0, 0.0, beta])

    weights.append(
        interaction.excitation_weight(velocity)
    )

    rates.append(
        interaction.scattering_rate_lab(velocity)
    )


# --------------------------------------------------
# Plot
# --------------------------------------------------

fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)

axes[0].plot(betas, weights)
axes[0].set_ylabel("Relative excitation")
axes[0].set_title("Laser-ion resonance")
axes[0].grid()

axes[1].plot(betas, rates)
axes[1].set_xlabel(r"Ion velocity $\beta$")
axes[1].set_ylabel("Scattering rate (1/s)")
axes[1].grid()

plt.tight_layout()
plt.show()




# --------------------------------------------------
# Compare finite and zero laser bandwidth
# --------------------------------------------------

monochromatic_laser = Laser(
    name="Monochromatic laser",
    energy_eV=laser.energy_eV,
    energy_sigma_eV=0.0,
    intensity=laser.intensity,
    direction=laser.direction,
)

monochromatic_interaction = LaserIonInteraction(
    ion=ion,
    transition=transition,
    laser=monochromatic_laser,
)

rates_monochromatic = []

for beta in betas:
    velocity = np.array([0.0, 0.0, beta])

    rates_monochromatic.append(
        monochromatic_interaction.scattering_rate_lab(velocity)
    )


fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(
    betas,
    rates,
    label=f"Gaussian spectrum ($\\sigma_E={laser.energy_sigma_eV:g}$ eV)",
)

ax.plot(
    betas,
    rates_monochromatic,
    "--",
    label="Monochromatic laser",
)

ax.set_xlabel(r"Ion velocity $\beta$")
ax.set_ylabel("Scattering rate (1/s)")
ax.set_title("Influence of laser bandwidth")
ax.grid()
ax.legend()

plt.tight_layout()
plt.show()



force = interaction.radiation_force_lab(beta_vector)

print()
print("Radiation force:")
print(f"Fx = {force[0]:.6e} N")
print(f"Fy = {force[1]:.6e} N")
print(f"Fz = {force[2]:.6e} N")
