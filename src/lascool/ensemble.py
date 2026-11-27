
import numpy as np

from .simulation import simulate_cooling
from .results import EnsembleResult


def simulate_ensemble(
    interaction,
    beta_mean,
    beta_sigma,
    n_ions,
    duration,
    n_points=400,
    seed=None,
    beta_initial=None,
):
    """
    Simulate an ensemble of non-interacting ions.

    Initial longitudinal velocities are sampled from a Gaussian
    distribution N(beta_mean, beta_sigma).

    All ions interact independently with the same laser field.

    Parameters
    ----------
    interaction:
        LaserIonInteraction instance.
    beta_mean:
        Mean initial longitudinal beta.
    beta_sigma:
        Standard deviation of the initial beta distribution.
    n_ions:
        Number of simulated ions.
    duration:
        Simulation duration in seconds.
    n_points:
        Number of time points.
    seed:
        Random seed for reproducibility.

    Returns
    -------
    EnsembleResult
    """

    if not np.isfinite(beta_mean) or abs(beta_mean) >= 1.0:
        raise ValueError("beta_mean must satisfy |beta_mean| < 1.")

    if not np.isfinite(beta_sigma) or beta_sigma < 0:
        raise ValueError("beta_sigma must be non-negative and finite.")

    if not isinstance(n_ions, (int, np.integer)) or n_ions < 1:
        raise ValueError("n_ions must be a positive integer.")

    """
    if n_points < 2:
        raise ValueError("n_points must be at least 2.")

    if duration <= 0:
        raise ValueError("duration must be positive.")
    """
    if not isinstance(n_points, (int, np.integer)) or n_points < 2:
        raise ValueError("n_points must be an integer of at least 2.")

    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("duration must be positive and finite.")






    if beta_initial is None:
        rng = np.random.default_rng(seed)

        beta_initial = rng.normal(
            loc=beta_mean,
            scale=beta_sigma,
            size=n_ions,
        )
    else:
        beta_initial = np.asarray(beta_initial, dtype=float)

        if beta_initial.shape != (n_ions,):
            raise ValueError(
                "beta_initial must contain exactly n_ions values."
            )

        beta_initial = beta_initial.copy()

    if not np.all(np.isfinite(beta_initial)):
        raise ValueError("Initial beta values must be finite.")

    if np.any(np.abs(beta_initial) >= 1.0):
        raise ValueError(
            "All initial beta values must satisfy |beta| < 1."
        )










    """
    rng = np.random.default_rng(seed)

    # Sample initial longitudinal velocities.
    beta_initial = rng.normal(
        loc=beta_mean,
        scale=beta_sigma,
        size=n_ions,
    )

    if np.any(np.abs(beta_initial) >= 1.0):
        raise ValueError(
            "The sampled velocity distribution contains |beta| >= 1. "
            "Reduce beta_sigma or choose a different beta_mean."
        )
    """

    # Simulate all ions independently.
    beta_ensemble = np.empty((n_ions, n_points))
    photon_counts = np.empty(n_ions)

    time = None

    for i, beta_z in enumerate(beta_initial):
        result = simulate_cooling(
            interaction=interaction,
            beta_initial=np.array([0.0, 0.0, beta_z]),
            duration=duration,
            n_points=n_points,
        )

        if time is None:
            time = result.time

        beta_ensemble[i] = result.beta[2]
        photon_counts[i] = result.photon_count

    return EnsembleResult(
        time=time,
        beta=beta_ensemble,
        beta_initial=beta_initial,
        photon_count=photon_counts,
    )


