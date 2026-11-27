from dataclasses import dataclass


@dataclass(frozen=True)
class Ion:
    """
    Physical properties of an ion.

    Parameters
    ----------
    name:
        Optional name or isotope designation.
    mass_kg:
        Ion mass in kg.
    charge_state:
        Charge state in units of elementary charge.
    """

    mass_kg: float
    charge_state: int
    name: str = "ion"

    def __post_init__(self):
        if self.mass_kg <= 0:
            raise ValueError("Ion mass must be positive.")

        if self.charge_state == 0:
            raise ValueError("Charge state must not be zero.")
