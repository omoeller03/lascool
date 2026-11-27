
from dataclasses import dataclass

import numpy as np


@dataclass
class SimulationResult:
    """
    Results of a laser-ion interaction simulation.

    All arrays are sampled at the time points stored in `time`.
    """

    time: np.ndarray

    position: np.ndarray
    beta: np.ndarray
    velocity: np.ndarray

    beta_magnitude: np.ndarray

    detuning_eV: np.ndarray
    scattering_rate: np.ndarray
    saturation_parameter: np.ndarray

    @property
    def duration(self) -> float:
        return float(self.time[-1] - self.time[0])

    @property
    def initial_beta(self) -> np.ndarray:
        return self.beta[:, 0]

    @property
    def final_beta(self) -> np.ndarray:
        return self.beta[:, -1]

    @property
    def initial_speed(self) -> float:
        return float(self.beta_magnitude[0])

    @property
    def final_speed(self) -> float:
        return float(self.beta_magnitude[-1])

    @property
    def delta_beta(self) -> float:
        """Reduction of the beta magnitude."""
        return self.initial_speed - self.final_speed

    @property
    def photon_count(self) -> float:
        """Total number of scattered photons in the laboratory frame."""
        return float(np.trapezoid(self.scattering_rate, self.time))





@dataclass
class EnsembleResult:
    time: np.ndarray
    beta: np.ndarray
    beta_initial: np.ndarray
    photon_count: np.ndarray

    @property
    def n_ions(self):
        return self.beta.shape[0]

    @property
    def mean_beta(self):
        return np.mean(self.beta, axis=0)

    @property
    def sigma_beta(self):
        return np.std(self.beta, axis=0)

    @property
    def delta_beta(self):
        return self.beta_initial[:, np.newaxis] - self.beta

    @property
    def mean_delta_beta(self):
        return np.mean(self.delta_beta, axis=0)

    @property
    def mean_photon_count(self):
        return float(np.mean(self.photon_count))
