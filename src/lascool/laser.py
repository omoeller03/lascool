from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Laser:
    """
    Laser with a Gaussian spectral energy distribution.

    Parameters
    ----------
    energy_eV:
        Central photon energy in the laboratory frame.
    intensity:
        Total laser intensity in W/m².
    direction:
        Unit vector in propagation direction.
    energy_sigma_eV:
        Standard deviation of the Gaussian laser spectrum in eV.
    name:
        Optional laser designation.
    """

    energy_eV: float
    intensity: float
    direction: tuple[float, float, float]
    name: str = "laser"
    energy_sigma_eV: float = 0.0

    def __post_init__(self):
        if not np.isfinite(self.energy_eV) or self.energy_eV <= 0:
            raise ValueError("Laser energy must be positive and finite.")

        if not np.isfinite(self.intensity) or self.intensity < 0:
            raise ValueError("Laser intensity must be non-negative and finite.")

        if (
            not np.isfinite(self.energy_sigma_eV)
            or self.energy_sigma_eV < 0
        ):
            raise ValueError(
                "Laser energy uncertainty must be non-negative and finite."
            )

        direction = np.asarray(self.direction, dtype=float)

        if direction.shape != (3,):
            raise ValueError("Laser direction must have three components.")

        if not np.all(np.isfinite(direction)):
            raise ValueError("Laser direction must contain finite values.")

        if not np.isclose(np.linalg.norm(direction), 1.0):
            raise ValueError("Laser direction must be normalized.")

    @property
    def photon_energy_joule(self) -> float:
        from .physics import E_CHARGE

        return self.energy_eV * E_CHARGE
