
from dataclasses import dataclass

import numpy as np


@dataclass
class CoolingScanResult:
    """Results of a one-dimensional laser energy scan."""

    laser_energies: np.ndarray
    final_beta: np.ndarray
    delta_beta: np.ndarray
    photon_count: np.ndarray

    @property
    def best_cooling_index(self) -> int:
        return int(np.argmax(self.delta_beta))

    @property
    def best_laser_energy(self) -> float:
        return float(self.laser_energies[self.best_cooling_index])


@dataclass
class CoolingMapResult:
    """Results of a two-dimensional laser energy and time scan."""

    laser_energies: np.ndarray
    time: np.ndarray
    cooling_map: np.ndarray

    @property
    def maximum_index(self) -> tuple[int, int]:
        return tuple(
            int(i) for i in np.unravel_index(
                np.argmax(self.cooling_map),
                self.cooling_map.shape,
            )
        )

    @property
    def best_laser_energy(self) -> float:
        return float(self.laser_energies[self.maximum_index[0]])

    @property
    def best_time(self) -> float:
        return float(self.time[self.maximum_index[1]])

    @property
    def maximum_cooling(self) -> float:
        return float(np.max(self.cooling_map))






@dataclass
class EnsembleDetuningScanResult:
    """Results of a laser-detuning scan for an ion ensemble."""

    detunings_eV: np.ndarray
    laser_energies_eV: np.ndarray

    initial_mean_beta: float
    initial_sigma_beta: float

    final_mean_beta: np.ndarray
    final_sigma_beta: np.ndarray

    mean_photon_count: np.ndarray

    @property
    def mean_delta_beta(self):
        return self.initial_mean_beta - self.final_mean_beta

    @property
    def sigma_reduction(self):
        return self.initial_sigma_beta - self.final_sigma_beta

    @property
    def relative_sigma(self):
        return self.final_sigma_beta / self.initial_sigma_beta

    @property
    def best_cooling_index(self):
        return int(np.argmin(self.final_sigma_beta))

    @property
    def best_detuning(self):
        return float(self.detunings_eV[self.best_cooling_index])

    @property
    def minimum_final_sigma(self):
        return float(np.min(self.final_sigma_beta))
