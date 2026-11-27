import numpy as np
from numpy.polynomial.hermite import hermgauss

from .physics import C, E_CHARGE, doppler_factor, gamma_from_beta
from .ion import Ion
from .transition import Transition
from .laser import Laser




class LaserIonInteraction:
    """
    Relativistic interaction between an ion and a laser.

    The first implementation assumes a closed two-level transition
    and a steady-state interaction.

    A Gaussian laser spectrum is treated as a weighted sum of
    monochromatic spectral components.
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
        """Rest-frame energy of the central laser frequency."""
        return (
            self.doppler_factor(beta_vector)
            * self.laser.energy_eV
        )

    def detuning_rest_eV(self, beta_vector: np.ndarray) -> float:
        """Detuning of the central laser frequency in the ion rest frame."""
        return (
            self.laser_energy_rest_eV(beta_vector)
            - self.transition.energy_eV
        )

    def detuning_eV(self, beta_vector: np.ndarray) -> float:
        """Alias for detuning_rest_eV()."""
        return self.detuning_rest_eV(beta_vector)

    def _spectral_components(self, order: int):
        """
        Return Gaussian-distributed laser energies and normalized weights.

        Gauss-Hermite quadrature integrates a Gaussian distribution
        with mean energy_eV and standard deviation energy_sigma_eV.
        """
        if order < 1:
            raise ValueError("Quadrature order must be at least 1.")

        if self.laser.energy_sigma_eV == 0.0:
            return (
                np.array([self.laser.energy_eV]),
                np.array([1.0]),
            )

        nodes, weights = hermgauss(order)

        energies = (
            self.laser.energy_eV
            + np.sqrt(2.0)
            * self.laser.energy_sigma_eV
            * nodes
        )

        # Normalize the Gaussian integration weights.
        weights = weights / np.sqrt(np.pi)

        # A Gaussian energy distribution formally extends to negative
        # energies. This is negligible when sigma << mean energy.
        if np.any(energies <= 0):
            raise ValueError(
                "Laser bandwidth is too large: quadrature includes "
                "non-positive photon energies."
            )

        return energies, weights

    def excitation_weight(
        self,
        beta_vector: np.ndarray,
        quadrature_order: int = 20,
    ) -> float:
        """
        Spectrally averaged relative Lorentzian excitation response.

        The result is normalized to a maximum value of one.
        """
        doppler = self.doppler_factor(beta_vector)
        energies, weights = self._spectral_components(quadrature_order)

        detunings = (
            doppler * energies
            - self.transition.energy_eV
        )

        linewidth = self.transition.linewidth_eV

        responses = 1.0 / (
            1.0 + (2.0 * detunings / linewidth) ** 2
        )

        return float(np.sum(weights * responses))

    def saturation_parameter(self, beta_vector: np.ndarray) -> float:
        """Saturation parameter for the total laser intensity."""
        doppler = self.doppler_factor(beta_vector)

        rest_intensity = doppler**2 * self.laser.intensity

        return (
            rest_intensity
            / self.transition.saturation_intensity
        )




    def _scattering_components(
        self,
        beta_vector: np.ndarray,
        quadrature_order: int = 20,
    ):
        """
        Calculate the scattering rate for each spectral component.

        Returns a list of tuples:
            (laser_energy_eV, spectral_weight, scattering_rate_rest)
        """
        doppler = self.doppler_factor(beta_vector)

        energies, weights = self._spectral_components(quadrature_order)

        linewidth = self.transition.linewidth_eV
        decay_rate = self.transition.decay_rate

        components = []

        for energy, weight in zip(energies, weights):
            detuning = (
                doppler * energy
                - self.transition.energy_eV
            )

            rest_intensity = (
                doppler**2
                * self.laser.intensity
                * weight
            )

            saturation = (
                rest_intensity
                / self.transition.saturation_intensity
            )

            denominator = (
                1.0
                + saturation
                + (2.0 * detuning / linewidth) ** 2
            )

            rate_rest = (
                0.5
                * decay_rate
                * saturation
                / denominator
            )

            components.append(
                (energy, weight, rate_rest)
            )

        return components



    def scattering_rate_rest(
        self,
        beta_vector: np.ndarray,
        quadrature_order: int = 20,
    ) -> float:
        """
        Total photon scattering rate in the ion rest frame.
        """
        components = self._scattering_components(
            beta_vector,
            quadrature_order,
        )

        return float(sum(rate for _, _, rate in components))




    def scattering_rate_rest_old(
        self,
        beta_vector: np.ndarray,
        quadrature_order: int = 20,
    ) -> float:
        """
        Spectrally averaged photon scattering rate in the ion rest frame.

        Each spectral component receives a fraction of the total
        laser intensity according to its normalized quadrature weight.

        This is an approximate model for an incoherent spectrum.
        """
        doppler = self.doppler_factor(beta_vector)

        energies, weights = self._spectral_components(quadrature_order)

        linewidth = self.transition.linewidth_eV
        decay_rate = self.transition.decay_rate

        total_rate = 0.0

        for energy, weight in zip(energies, weights):
            detuning = (
                doppler * energy
                - self.transition.energy_eV
            )

            # Transform the intensity into the ion rest frame.
            rest_intensity = (
                doppler**2
                * self.laser.intensity
                * weight
            )

            saturation = (
                rest_intensity
                / self.transition.saturation_intensity
            )

            denominator = (
                1.0
                + saturation
                + (2.0 * detuning / linewidth) ** 2
            )

            rate = (
                0.5
                * decay_rate
                * saturation
                / denominator
            )

            total_rate += rate

        return float(total_rate)

    def scattering_rate_lab(
        self,
        beta_vector: np.ndarray,
        quadrature_order: int = 20,
    ) -> float:
        """Photon scattering rate per unit laboratory time."""
        return (
            self.scattering_rate_rest(
                beta_vector,
                quadrature_order,
            )
            / self.gamma(beta_vector)
        )





    def radiation_force_lab(
        self,
        beta_vector: np.ndarray,
        quadrature_order: int = 20,
    ) -> np.ndarray:
        """
        Mean radiation force acting on the ion in the laboratory frame.

        Assumptions:
        - closed two-level transition
        - steady-state scattering
        - isotropic spontaneous emission in the ion rest frame
        - incoherent Gaussian laser spectrum

        Returns
        -------
        numpy.ndarray
            Mean force vector in Newton.
        """
        beta_vector = np.asarray(beta_vector, dtype=float)

        if beta_vector.shape != (3,):
            raise ValueError("beta_vector must have exactly three components.")

        beta_squared = np.dot(beta_vector, beta_vector)

        if not np.all(np.isfinite(beta_vector)) or beta_squared >= 1.0:
            raise ValueError("Ion velocity must be finite and smaller than c.")

        gamma = gamma_from_beta(np.sqrt(beta_squared))

        direction = np.asarray(self.laser.direction, dtype=float)
        transition_energy = self.transition.energy_eV * E_CHARGE

        components = self._scattering_components(
            beta_vector,
            quadrature_order,
        )

        force = np.zeros(3)

        for energy, _, rate_rest in components:
            rate_lab = rate_rest / gamma

            momentum_absorption = (
                energy * E_CHARGE / C
            ) * direction

            momentum_emission = (
                gamma
                * transition_energy
                / C
            ) * beta_vector

            force += rate_lab * (
                momentum_absorption - momentum_emission
            )

        return force









    def radiation_force_lab_old(
        self,
        beta_vector: np.ndarray,
        quadrature_order: int = 20,
    ) -> np.ndarray:
        """
        Mean radiation force acting on the ion in the laboratory frame.

        Assumptions:
        - closed two-level transition
        - steady-state scattering
        - isotropic spontaneous emission in the ion rest frame
        - incoherent Gaussian laser spectrum

        Returns
        -------
        numpy.ndarray
            Mean force vector in Newton.
        """
        beta_vector = np.asarray(beta_vector, dtype=float)

        if beta_vector.shape != (3,):
            raise ValueError("beta_vector must have exactly three components.")

        beta_squared = np.dot(beta_vector, beta_vector)

        if not np.all(np.isfinite(beta_vector)) or beta_squared >= 1.0:
            raise ValueError("Ion velocity must be finite and smaller than c.")

        gamma = gamma_from_beta(np.sqrt(beta_squared))
        doppler = self.doppler_factor(beta_vector)

        energies, weights = self._spectral_components(quadrature_order)

        direction = np.asarray(self.laser.direction, dtype=float)
        transition_energy = self.transition.energy_eV

        force = np.zeros(3)

        for energy, weight in zip(energies, weights):
            detuning = (
                doppler * energy
                - transition_energy
            )

            rest_intensity = (
                doppler**2
                * self.laser.intensity
                * weight
            )

            saturation = (
                rest_intensity
                / self.transition.saturation_intensity
            )

            denominator = (
                1.0
                + saturation
                + (2.0 * detuning / self.transition.linewidth_eV) ** 2
            )

            rate_rest = (
                0.5
                * self.transition.decay_rate
                * saturation
                / denominator
            )

            rate_lab = rate_rest / gamma

            # Absorption momentum in the laboratory frame.
            momentum_absorption = (
                energy * E_CHARGE / C
            ) * direction

            # Mean emitted-photon momentum in the laboratory frame.
            momentum_emission = (
                gamma
                * transition_energy
                * E_CHARGE
                / C
            ) * beta_vector

            force += rate_lab * (
                momentum_absorption
                - momentum_emission
            )

        return force


    def beta_derivative_lab(
        self,
        beta_vector: np.ndarray,
        quadrature_order: int = 20,
    ) -> np.ndarray:
        """
        Time derivative of the ion's beta vector in the laboratory frame.
        """
        beta_vector = np.asarray(beta_vector, dtype=float)

        force = self.radiation_force_lab(
            beta_vector,
            quadrature_order,
        )

        beta_squared = np.dot(beta_vector, beta_vector)
        gamma = gamma_from_beta(np.sqrt(beta_squared))

        return (
            force
            - beta_vector * np.dot(beta_vector, force)
        ) / (gamma * self.ion.mass_kg * C)

    def acceleration_lab(
        self,
        beta_vector: np.ndarray,
        quadrature_order: int = 20,
    ) -> np.ndarray:
        """Ion acceleration in the laboratory frame, in m/s²."""
        return C * self.beta_derivative_lab(
            beta_vector,
            quadrature_order,
        )









