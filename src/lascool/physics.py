import numpy as np

# SI constants
C = 299_792_458.0
H = 6.626_070_15e-34
HBAR = H / (2.0 * np.pi)
E_CHARGE = 1.602_176_634e-19
EPSILON_0 = 8.854_187_8128e-12


def gamma_from_beta(beta: float) -> float:
    """Lorentz factor for a given beta = v/c."""
    if not 0.0 <= abs(beta) < 1.0:
        raise ValueError("beta must satisfy |beta| < 1")

    return 1.0 / np.sqrt(1.0 - beta**2)


def doppler_factor(
    beta_vector: np.ndarray,
    direction: np.ndarray,
) -> float:
    """
    Relativistic Doppler factor for a photon.

    beta_vector:
        Ion velocity divided by c.

    direction:
        Unit vector in laser propagation direction.

    Returns:
        D = gamma * (1 - beta_vector · direction)
    """
    beta_vector = np.asarray(beta_vector, dtype=float)
    direction = np.asarray(direction, dtype=float)

    if beta_vector.shape != (3,) or direction.shape != (3,):
        raise ValueError("Both vectors must have exactly three components.")

    beta_squared = np.dot(beta_vector, beta_vector)

    if beta_squared >= 1.0:
        raise ValueError("Ion velocity must be smaller than the speed of light.")

    norm = np.linalg.norm(direction)

    if not np.isclose(norm, 1.0):
        raise ValueError("Laser direction must be a unit vector.")

    gamma = 1.0 / np.sqrt(1.0 - beta_squared)

    return gamma * (1.0 - np.dot(beta_vector, direction))
