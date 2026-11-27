import numpy as np

from .ion import Ion
from .transition import Transition
from .laser import Laser
from .physics import doppler_factor, gamma_from_beta


class LaserIonInteraction:
    """
    Relativistic interaction between an ion and a laser.

    The first implementation assumes a closed two-level transition.
    """

    def __init__(
        self,
        ion: Ion,
        transition: Transition,
        laser: Laser,
    ):
        self.ion = ion
        self.transition = transition
        self.laser = laser

    def doppler_factor(self, beta_vector: np.ndarray) -> float:
        return doppler_factor(
            beta_vector,
            np.asarray(self.laser.direction),
        )

    def gamma(self, beta_vector: np.ndarray) -> float:
        beta = np.linalg.norm(beta_vector)
        return gamma_from_beta(beta)

    def laser_energy_rest_eV(self, beta_vector: np.ndarray) -> float:
        """Laser photon energy in the ion rest frame."""
        return self.doppler_factor(beta_vector) * self.laser.energy_eV

    def detuning_eV(self, beta_vector: np.ndarray) -> float:
        """Detuning in the ion rest frame."""
        return (
            self.laser_energy_rest_eV(beta_vector)
            - self.transition.energy_eV
        )

    def excitation_weight(self, beta_vector: np.ndarray) -> float:
        """
        Relative Lorentzian resonance response.

        This is not an absolute excitation probability.
        """
        detuning = self.detuning_eV(beta_vector)
        linewidth = self.transition.linewidth_eV

        return 1.0 / (
            1.0 + (2.0 * detuning / linewidth) ** 2
        )

    def saturation_parameter(self, beta_vector: np.ndarray) -> float:
        """Saturation parameter in the ion rest frame."""
        doppler = self.doppler_factor(beta_vector)

        rest_intensity = doppler**2 * self.laser.intensity

        return rest_intensity / self.transition.saturation_intensity

    def scattering_rate_rest(self, beta_vector: np.ndarray) -> float:
        """
        Photon scattering rate in the ion rest frame.

        Steady-state two-level approximation.
        """
        detuning = self.detuning_eV(beta_vector)
        linewidth = self.transition.linewidth_eV

        saturation = self.saturation_parameter(beta_vector)

        gamma = self.transition.decay_rate

        denominator = (
            1.0
            + saturation
            + (2.0 * detuning / linewidth) ** 2
        )

        return 0.5 * gamma * saturation / denominator

    def scattering_rate_lab(self, beta_vector: np.ndarray) -> float:
        """Photon scattering rate in the laboratory frame."""
        return (
            self.scattering_rate_rest(beta_vector)
            / self.gamma(beta_vector)
        )
