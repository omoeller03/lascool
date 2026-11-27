from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
#from scipy.integrate._ivp.ivp import OdeResult

from .interaction import LaserIonInteraction
from .physics import C


@dataclass
class IonDynamics:
    """
    Time evolution of an ion under the radiation force of a laser.

    The laser field is assumed to be spatially homogeneous and
    time-independent.

    The state vector consists of:

        [x, y, z, beta_x, beta_y, beta_z]
    """

    interaction: LaserIonInteraction

    def _equations_of_motion(
        self,
        time: float,
        state: np.ndarray,
    ) -> np.ndarray:
        """Relativistic equations of motion."""

        position = state[:3]
        beta_vector = state[3:]

        # Position derivative.
        position_derivative = C * beta_vector

        # Velocity derivative.
        beta_derivative = self.interaction.beta_derivative_lab(
            beta_vector
        )

        return np.concatenate((
            position_derivative,
            beta_derivative,
        ))

    def simulate(
        self,
        beta_initial: np.ndarray,
        duration: float,
        position_initial: np.ndarray | None = None, # = np.zeros(3),
        t_eval: np.ndarray | None = None,
        method: str = "DOP853",
        rtol: float = 1e-8,
        atol: float = 1e-10,
    ): # -> OdeResult:
        """
        Simulate the ion trajectory.

        Parameters
        ----------
        beta_initial:
            Initial velocity divided by c.
        duration:
            Simulation duration in seconds.
        position_initial:
            Initial position in metres.
        t_eval:
            Optional array of evaluation times in seconds.
        method:
            Integration method used by solve_ivp.
        rtol, atol:
            Relative and absolute integration tolerances.

        Returns
        -------
        scipy.integrate.OdeResult
            Numerical solution. The first three rows of solution.y
            contain position, the last three rows contain beta.
        """

        beta_initial = np.asarray(beta_initial, dtype=float)
        #position_initial = np.asarray(position_initial, dtype=float)

        if position_initial is None:
            position_initial = np.zeros(3)
        else:
            position_initial = np.asarray(position_initial, dtype=float)

        if beta_initial.shape != (3,):
            raise ValueError("beta_initial must have three components.")

        if position_initial.shape != (3,):
            raise ValueError("position_initial must have three components.")

        if not np.all(np.isfinite(beta_initial)):
            raise ValueError("Initial velocity must be finite.")

        if not np.all(np.isfinite(position_initial)):
            raise ValueError("Initial position must be finite.")

        if np.dot(beta_initial, beta_initial) >= 1.0:
            raise ValueError("Initial ion velocity must be smaller than c.")

        if not np.isfinite(duration) or duration <= 0:
            raise ValueError("Duration must be positive and finite.")

        if t_eval is not None:
            t_eval = np.asarray(t_eval, dtype=float)

            if t_eval.ndim != 1 or len(t_eval) == 0:
                raise ValueError("t_eval must be a non-empty one-dimensional array.")

            if (
                not np.all(np.isfinite(t_eval))
                or np.any(np.diff(t_eval) <= 0)
                or t_eval[0] < 0
                or t_eval[-1] > duration
            ):
                raise ValueError(
                    "t_eval must be strictly increasing and lie "
                    "between 0 and duration."
                )

        initial_state = np.concatenate((
            position_initial,
            beta_initial,
        ))

        solution = solve_ivp(
            fun=self._equations_of_motion,
            t_span=(0.0, duration),
            y0=initial_state,
            t_eval=t_eval,
            method=method,
            rtol=rtol,
            atol=atol,
        )

        if not solution.success:
            raise RuntimeError(
                f"Ion trajectory integration failed: {solution.message}"
            )

        return solution
