
import argparse

import numpy as np

from .ion import Ion
from .transition import Transition
from .laser import Laser
from .interaction import LaserIonInteraction
from .simulation import simulate_cooling
from .scans import scan_laser_energy, scan_cooling_map
from .ensemble import simulate_ensemble
from .ensemble_scans import scan_ensemble_detuning


from .plotting import (
    plot_velocity,
    plot_position,
    plot_interaction,
    plot_cooling_scan,
    plot_cooling_map,
    plot_ensemble_statistics,
    plot_ensemble_distribution,
    plot_ensemble_initial_final,
    plot_ensemble_detuning_scan,
)


ATOMIC_MASS_UNIT = 1.66053906660e-27


def build_parser():
    parser = argparse.ArgumentParser(
        description="Relativistic laser-ion interaction and cooling simulations"
    )

    # General parameters
    parser.add_argument(
        "--mode",
        choices=["simulation", "energy-scan", "cooling-map", "ensemble", "detuning-scan"],
        default="simulation",
        help="Simulation mode (default: simulation)",
    )

    parser.add_argument(
        "--beta",
        type=float,
        required=True,
        help="Initial ion velocity in units of c",
    )

    # Ensemble parameters
    parser.add_argument(
        "--beta-sigma",
        type=float,
        default=1e-4,
        help="Initial longitudinal velocity spread (standard deviation)",
    )

    parser.add_argument(
        "--n-ions",
        type=int,
        default=1000,
        help="Number of ions in the ensemble",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducible ensemble simulations",
    )

    # Ensemble detuning scan
    parser.add_argument(
        "--detuning-range",
        type=float,
        nargs=2,
        default=(-0.1, 0.1),
        metavar=("MIN", "MAX"),
        help="Laboratory laser energy detuning range in eV",
    )

    parser.add_argument(
        "--detuning-points",
        type=int,
        default=51,
        help="Number of detuning points",
    )

    parser.add_argument(
        "--duration",
        type=float,
        default=1e-6,
        help="Simulation duration in seconds",
    )

    # Ion parameters
    parser.add_argument(
        "--ion-mass-u",
        type=float,
        default=48.0,
        help="Ion mass in atomic mass units",
    )

    parser.add_argument(
        "--charge-state",
        type=int,
        default=19,
        help="Ion charge state",
    )

    # Transition parameters
    parser.add_argument(
        "--transition-energy",
        type=float,
        default=1000.0,
        help="Transition energy in eV",
    )

    parser.add_argument(
        "--linewidth",
        type=float,
        default=0.1,
        help="Transition linewidth in eV",
    )

    parser.add_argument(
        "--saturation-intensity",
        type=float,
        default=1e4,
        help="Saturation intensity in W/m^2",
    )

    # Laser parameters
    parser.add_argument(
        "--laser-energy",
        type=float,
        default=None,
        help="Laser photon energy in eV (default: initial resonance)",
    )

    parser.add_argument(
        "--laser-intensity",
        type=float,
        default=100.0,
        help="Laser intensity in W/m^2",
    )

    parser.add_argument(
        "--laser-energy-sigma",
        type=float,
        default=0.0,
        help="Gaussian laser energy bandwidth sigma in eV",
    )

    # Scan parameters
    parser.add_argument(
        "--energy-range",
        type=float,
        nargs=2,
        default=None,
        metavar=("MIN", "MAX"),
        help="Laser energy scan range in eV",
    )

    parser.add_argument(
        "--energy-points",
        type=int,
        default=81,
        help="Number of laser energy points in scans",
    )

    parser.add_argument(
        "--time-points",
        type=int,
        default=400,
        help="Number of time points in cooling-map scans",
    )

    # Simulation resolution
    parser.add_argument(
        "--points",
        type=int,
        default=1000,
        help="Number of time points for a single simulation",
    )

    # Plotting
    parser.add_argument(
        "--plot",
        choices=["velocity", "position", "interaction", "all", "none"],
        default="all",
        help="Plots for single simulations",
    )

    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Save scan plot to this file",
    )

    parser.add_argument(
        "--ensemble-output",
        type=str,
        default="ensemble",
        help="Filename prefix for ensemble points",
    )

    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Do not display plots interactively",
    )

    return parser


def create_system(args):
    """Create ion, transition and initial ion velocity."""

    ion = Ion(
        mass_kg=args.ion_mass_u * ATOMIC_MASS_UNIT,
        charge_state=args.charge_state,
        name="ion",
    )

    transition = Transition(
        energy_eV=args.transition_energy,
        linewidth_eV=args.linewidth,
        saturation_intensity=args.saturation_intensity,
        name="transition",
    )

    beta_initial = np.array([0.0, 0.0, args.beta])

    return ion, transition, beta_initial


def initial_resonance_energy(transition, beta_initial):
    """Resonance energy for a counter-propagating laser."""

    beta_magnitude = np.linalg.norm(beta_initial)
    gamma = 1.0 / np.sqrt(1.0 - beta_magnitude**2)

    # Laser propagates opposite to the ion velocity.
    return transition.energy_eV / (gamma * (1.0 + beta_magnitude))


def get_energy_range(args, resonance_energy):
    """Return the requested scan range or a default range."""

    if args.energy_range is None:
        return resonance_energy - 1.0, resonance_energy + 1.0

    energy_min, energy_max = args.energy_range

    if energy_min <= 0 or energy_max <= energy_min:
        raise ValueError(
            "Energy range must satisfy 0 < MIN < MAX."
        )

    return energy_min, energy_max


def run_simulation(args, ion, transition, beta_initial, resonance_energy):
    laser_energy = (
        resonance_energy
        if args.laser_energy is None
        else args.laser_energy
    )

    laser = Laser(
        energy_eV=laser_energy,
        intensity=args.laser_intensity,
        direction=(0.0, 0.0, -1.0),
        energy_sigma_eV=args.laser_energy_sigma,
    )

    interaction = LaserIonInteraction(
        ion=ion,
        transition=transition,
        laser=laser,
    )

    result = simulate_cooling(
        interaction=interaction,
        beta_initial=beta_initial,
        duration=args.duration,
        n_points=args.points,
    )

    print("\nSimulation results")
    print("------------------")
    print(f"Ion mass:           {args.ion_mass_u:.4f} u")
    print(f"Charge state:       {args.charge_state:+d}")
    print(f"Transition energy:  {transition.energy_eV:.6f} eV")
    print(f"Transition width:   {transition.linewidth_eV:.6g} eV")
    print(f"Laser energy:       {laser_energy:.6f} eV")
    print(f"Laser intensity:    {args.laser_intensity:.6g} W/m²")
    print(f"Initial beta:       {result.initial_speed:.8f}")
    print(f"Final beta:         {result.final_speed:.8f}")
    print(f"Delta beta:         {result.delta_beta:.8e}")
    print(f"Photon count:       {result.photon_count:.2f}")

    if args.plot in ("velocity", "all"):
        plot_velocity(result, show=not args.no_show)

    if args.plot in ("position", "all"):
        plot_position(result, show=not args.no_show)

    if args.plot in ("interaction", "all"):
        plot_interaction(result, show=not args.no_show)


def run_energy_scan(args, ion, transition, beta_initial, resonance_energy):
    energy_min, energy_max = get_energy_range(args, resonance_energy)

    result = scan_laser_energy(
        ion=ion,
        transition=transition,
        beta_initial=beta_initial,
        laser_intensity=args.laser_intensity,
        laser_direction=(0.0, 0.0, -1.0),
        energy_min=energy_min,
        energy_max=energy_max,
        energy_points=args.energy_points,
        duration=args.duration,
        energy_sigma_eV=args.laser_energy_sigma,
        n_time_points=args.time_points,
    )

    best_index = result.best_cooling_index

    print("\nLaser energy scan")
    print("-----------------")
    print(f"Energy range:       {energy_min:.6f} - {energy_max:.6f} eV")
    print(f"Best laser energy:  {result.best_laser_energy:.6f} eV")
    print(f"Maximum cooling:    {result.delta_beta[best_index]:.8e}")
    print(f"Photon count:       {result.photon_count[best_index]:.2f}")

    plot_cooling_scan(
        result,
        save=args.output,
        show=not args.no_show,
    )


def run_cooling_map(args, ion, transition, beta_initial, resonance_energy):
    energy_min, energy_max = get_energy_range(args, resonance_energy)

    result = scan_cooling_map(
        ion=ion,
        transition=transition,
        beta_initial=beta_initial,
        laser_intensity=args.laser_intensity,
        laser_direction=(0.0, 0.0, -1.0),
        energy_min=energy_min,
        energy_max=energy_max,
        energy_points=args.energy_points,
        duration=args.duration,
        time_points=args.time_points,
        energy_sigma_eV=args.laser_energy_sigma,
    )

    print("\n2D cooling map")
    print("--------------")
    print(f"Energy range:       {energy_min:.6f} - {energy_max:.6f} eV")
    print(f"Best laser energy:  {result.best_laser_energy:.6f} eV")
    print(f"Best time:          {result.best_time * 1e6:.3f} µs")
    print(f"Maximum cooling:    {result.maximum_cooling:.8e}")

    plot_cooling_map(
        result,
        save=args.output,
        show=not args.no_show,
    )



def create_interaction(args, ion, transition, resonance_energy):
    """Create the laser-ion interaction."""

    laser_energy = (
        resonance_energy
        if args.laser_energy is None
        else args.laser_energy
    )

    laser = Laser(
        energy_eV=laser_energy,
        intensity=args.laser_intensity,
        direction=(0.0, 0.0, -1.0),
        energy_sigma_eV=args.laser_energy_sigma,
    )

    return LaserIonInteraction(
        ion=ion,
        transition=transition,
        laser=laser,
    )


"""
def run_ensemble(args, ion, transition, beta_initial, resonance_energy):
    interaction = create_interaction(
        args, ion, transition, resonance_energy
    )

    result = simulate_ensemble(
        interaction=interaction,
        beta_mean=args.beta,
        beta_sigma=args.beta_sigma,
        n_ions=args.n_ions,
        duration=args.duration,
        n_points=args.points,
        seed=args.seed,
    )

    print("\nEnsemble simulation")
    print("-------------------")
    print(f"Number of ions:       {result.n_ions}")
    print(f"Initial mean beta:    {result.mean_beta[0]:.8f}")
    print(f"Initial sigma beta:   {result.sigma_beta[0]:.8e}")
    print(f"Final mean beta:      {result.mean_beta[-1]:.8f}")
    print(f"Final sigma beta:     {result.sigma_beta[-1]:.8e}")
    print(f"Mean delta beta:      {result.mean_delta_beta[-1]:.8e}")
    print(f"Mean photon count:    {result.mean_photon_count:.2f}")
"""


def run_ensemble(args, ion, transition, beta_initial, resonance_energy):
    interaction = create_interaction(
        args, ion, transition, resonance_energy
    )

    result = simulate_ensemble(
        interaction=interaction,
        beta_mean=args.beta,
        beta_sigma=args.beta_sigma,
        n_ions=args.n_ions,
        duration=args.duration,
        n_points=args.points,
        seed=args.seed,
    )

    print("\nEnsemble simulation")
    print("-------------------")
    print(f"Number of ions:       {result.n_ions}")
    print(f"Initial mean beta:    {result.mean_beta[0]:.8f}")
    print(f"Initial sigma beta:   {result.sigma_beta[0]:.8e}")
    print(f"Final mean beta:      {result.mean_beta[-1]:.8f}")
    print(f"Final sigma beta:     {result.sigma_beta[-1]:.8e}")
    print(f"Mean delta beta:      {result.mean_delta_beta[-1]:.8e}")
    print(f"Mean photon count:    {result.mean_photon_count:.2f}")

    # Generate ensemble plots.
    prefix = args.ensemble_output

    plot_ensemble_initial_final(
        result,
        save=f"{prefix}_initial_final.png",
        show=not args.no_show,
    )

    plot_ensemble_statistics(
        result,
        save=f"{prefix}_statistics.png",
        show=not args.no_show,
    )

    plot_ensemble_distribution(
        result,
        coordinate="beta",
        density=False,
        save=f"{prefix}_distribution.png",
        show=not args.no_show,
    )



def run_detuning_scan(args, ion, transition, beta_initial, resonance_energy):
    interaction = create_interaction(
        args, ion, transition, resonance_energy
    )

    detuning_min, detuning_max = args.detuning_range

    result = scan_ensemble_detuning(
        interaction=interaction,
        beta_mean=args.beta,
        beta_sigma=args.beta_sigma,
        n_ions=args.n_ions,
        detuning_range=(detuning_min, detuning_max),
        n_detunings=args.detuning_points,
        duration=args.duration,
        n_points=args.points,
        seed=args.seed,
    )

    best_index = result.best_cooling_index

    print("\nEnsemble detuning scan")
    print("----------------------")
    print(f"Detuning range:       {detuning_min:+.6f} to {detuning_max:+.6f} eV")
    print(f"Number of ions:       {args.n_ions}")
    print(f"Initial mean beta:    {result.initial_mean_beta:.8f}")
    print(f"Initial sigma beta:   {result.initial_sigma_beta:.8e}")
    print(f"Best detuning:        {result.best_detuning:+.6f} eV")
    print(f"Minimum final sigma:  {result.minimum_final_sigma:.8e}")
    print(f"Sigma reduction:      {result.sigma_reduction[best_index]:.8e}")
    print(f"Mean delta beta:      {result.mean_delta_beta[best_index]:.8e}")
    print(f"Mean photon count:    {result.mean_photon_count[best_index]:.2f}")

    plot_ensemble_detuning_scan(
        result,
        save=args.output,
        show=not args.no_show,
    )




















def main():
    parser = build_parser()
    args = parser.parse_args()

    if not 0.0 <= abs(args.beta) < 1.0:
        parser.error("--beta must satisfy |beta| < 1")

    if args.duration <= 0:
        parser.error("--duration must be positive")

    if args.ion_mass_u <= 0:
        parser.error("--ion-mass-u must be positive")

    if args.transition_energy <= 0:
        parser.error("--transition-energy must be positive")

    if args.linewidth <= 0:
        parser.error("--linewidth must be positive")

    if args.saturation_intensity <= 0:
        parser.error("--saturation-intensity must be positive")

    if args.laser_intensity < 0:
        parser.error("--laser-intensity must be non-negative")

    if args.laser_energy is not None and args.laser_energy <= 0:
        parser.error("--laser-energy must be positive")

    if args.laser_energy_sigma < 0:
        parser.error("--laser-energy-sigma must be non-negative")

    if args.energy_points < 2:
        parser.error("--energy-points must be at least 2")

    if args.time_points < 2:
        parser.error("--time-points must be at least 2")

    if args.points < 2:
        parser.error("--points must be at least 2")

    if args.beta_sigma < 0:
        parser.error("--beta-sigma must be non-negative")

    if args.n_ions < 1:
        parser.error("--n-ions must be at least 1")

    if args.detuning_points < 2:
        parser.error("--detuning-points must be at least 2")

    if args.detuning_range[1] <= args.detuning_range[0]:
        parser.error("--detuning-range must satisfy MIN < MAX")




    ion, transition, beta_initial = create_system(args)
    resonance_energy = initial_resonance_energy(transition, beta_initial)


    if args.mode == "simulation" and args.laser_energy is not None:
        if args.laser_energy <= 0:
            parser.error("--laser-energy must be positive")



    if args.mode == "simulation":
        run_simulation(
            args, ion, transition, beta_initial, resonance_energy
        )


    elif args.mode == "energy-scan":
        run_energy_scan(
            args, ion, transition, beta_initial, resonance_energy
        )

    elif args.mode == "cooling-map":
        run_cooling_map(
            args, ion, transition, beta_initial, resonance_energy
        )

    elif args.mode == "ensemble":
        run_ensemble(
            args, ion, transition, beta_initial, resonance_energy
        )

    elif args.mode == "detuning-scan":
        run_detuning_scan(
            args, ion, transition, beta_initial, resonance_energy
        )



if __name__ == "__main__":
    main()
