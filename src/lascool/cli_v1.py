
import argparse

import numpy as np

from .ion import Ion
from .transition import Transition
from .laser import Laser
from .interaction import LaserIonInteraction
from .simulation import simulate_cooling
from .physics import E_CHARGE
from .plotting import (
    plot_velocity,
    plot_position,
    plot_interaction,
)


ATOMIC_MASS_UNIT = 1.66053906660e-27


def build_parser():
    parser = argparse.ArgumentParser(
        description="Relativistic laser cooling simulation"
    )

    # Ion parameters
    parser.add_argument(
        "--ion-mass-u",
        type=float,
        default=48.0,
        help="Ion mass in atomic mass units (default: 48)",
    )

    parser.add_argument(
        "--charge-state",
        type=int,
        default=19,
        help="Ion charge state (default: 19)",
    )

    # Transition parameters
    parser.add_argument(
        "--transition-energy",
        type=float,
        default=1000.0,
        help="Transition energy in eV (default: 1000)",
    )

    parser.add_argument(
        "--linewidth",
        type=float,
        default=0.1,
        help="Transition linewidth in eV (default: 0.1)",
    )

    parser.add_argument(
        "--saturation-intensity",
        type=float,
        default=1e4,
        help="Saturation intensity in W/m^2 (default: 10000)",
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
        help="Laser intensity in W/m^2 (default: 100)",
    )

    # Simulation parameters
    parser.add_argument(
        "--beta",
        type=float,
        required=True,
        help="Initial ion velocity in units of c",
    )

    parser.add_argument(
        "--duration",
        type=float,
        default=1e-6,
        help="Simulation duration in seconds (default: 1e-6)",
    )

    parser.add_argument(
        "--points",
        type=int,
        default=1000,
        help="Number of simulation points (default: 1000)",
    )

    parser.add_argument(
        "--plot",
        choices=["velocity", "position", "interaction", "all", "none"],
        default="all",
        help="Plots to generate",
    )

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if not 0.0 <= abs(args.beta) < 1.0:
        parser.error("--beta must satisfy |beta| < 1")

    if args.duration <= 0:
        parser.error("--duration must be positive")

    if args.points < 2:
        parser.error("--points must be at least 2")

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

    gamma = 1.0 / np.sqrt(1.0 - args.beta**2)

    if args.laser_energy is None:
        # Counter-propagating laser, initially resonant
        laser_energy = transition.energy_eV / (
            gamma * (1.0 + args.beta)
        )
    else:
        laser_energy = args.laser_energy

    laser = Laser(
        energy_eV=laser_energy,
        intensity=args.laser_intensity,
        direction=(0.0, 0.0, -1.0),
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
        plot_velocity(result)

    if args.plot in ("position", "all"):
        plot_position(result)

    if args.plot in ("interaction", "all"):
        plot_interaction(result)


if __name__ == "__main__":
    main()
