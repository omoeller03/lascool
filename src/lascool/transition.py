from dataclasses import dataclass

from .physics import HBAR, E_CHARGE


@dataclass(frozen=True)
class Transition:
    """
    Two-level transition.

    Parameters
    ----------
    energy_eV:
        Transition energy in eV.
    linewidth_eV:
        Natural linewidth (FWHM) in eV.
    saturation_intensity:
        Saturation intensity in W/m².
    name:
        Optional transition designation.
    """

    energy_eV: float
    linewidth_eV: float
    saturation_intensity: float
    name: str = "transition"

    def __post_init__(self):
        if self.energy_eV <= 0:
            raise ValueError("Transition energy must be positive.")

        if self.linewidth_eV <= 0:
            raise ValueError("Linewidth must be positive.")

        if self.saturation_intensity <= 0:
            raise ValueError("Saturation intensity must be positive.")

    @property
    def energy_joule(self) -> float:
        return self.energy_eV * E_CHARGE

    @property
    def linewidth_joule(self) -> float:
        return self.linewidth_eV * E_CHARGE

    @property
    def decay_rate(self) -> float:
        """Natural population decay rate in 1/s."""
        return self.linewidth_joule / HBAR

    @property
    def lifetime(self) -> float:
        """Excited-state lifetime in seconds."""
        return 1.0 / self.decay_rate
