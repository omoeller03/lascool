import numpy as np

from lascool.plotting import plot_ensemble_initial_final
from lascool import Ion, Transition, Laser, LaserIonInteraction
from lascool.ensemble import simulate_ensemble
from lascool.plotting import (
    plot_ensemble_statistics,
    plot_ensemble_distribution,
)


# Ion
ion = Ion(
    mass_kg=140 * 1.66053906660e-27,
    charge_state=20,
    name="Ion-140",
)

# Transition
transition = Transition(
    energy_eV=1000.0,
    linewidth_eV=0.1,
    saturation_intensity=10000.0,
)

# Initial ensemble distribution
beta_mean = 0.5
beta_sigma = 1e-4
n_ions = 2000

# Laser
gamma = 1.0 / np.sqrt(1.0 - beta_mean**2)
laser_energy = transition.energy_eV / (gamma * (1.0 + beta_mean))

laser = Laser(
    energy_eV=laser_energy,
    intensity=100.0,
    direction=(0.0, 0.0, -1.0),
    energy_sigma_eV=0.0001,
)

interaction = LaserIonInteraction(
    ion=ion,
    transition=transition,
    laser=laser,
)

# Ensemble simulation
result = simulate_ensemble(
    interaction=interaction,
    beta_mean=beta_mean,
    beta_sigma=beta_sigma,
    n_ions=n_ions,
    duration=15e-6,
    n_points=400,
    seed=42,
)

print("\nEnsemble simulation")
print("-------------------")
print(f"Number of ions:       {result.n_ions}")
print(f"Initial mean beta:    {np.mean(result.beta_initial):.8f}")
print(f"Initial sigma beta:   {np.std(result.beta_initial):.8e}")
print(f"Final mean beta:      {result.mean_beta[-1]:.8f}")
print(f"Final sigma beta:     {result.sigma_beta[-1]:.8e}")
print(f"Mean delta beta:      {result.mean_delta_beta[-1]:.8e}")
print(f"Mean photon count:    {result.mean_photon_count:.2f}")

# Mean and standard deviation
plot_ensemble_statistics(
    result,
    save="ensemble_statistics.png",
    show=False
)

# Time evolution of the velocity distribution
plot_ensemble_distribution(
    result,
    bins=100,
    coordinate="beta",
    save="ensemble_distribution.png",
    show=False
)

# Same distribution relative to the initial ensemble mean
plot_ensemble_distribution(
    result,
    bins=100,
    coordinate="delta_beta",
    save="ensemble_distribution_delta_beta.png",
    show=False
)



plot_ensemble_initial_final(
    result,
    bins=100,
    save="ensemble_initial_final.png",
    show=False
)





