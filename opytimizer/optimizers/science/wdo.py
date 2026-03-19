"""Wind Driven Optimization.
"""

from typing import Any, Dict, Optional

import numpy as np

import opytimizer.math.random as r
import opytimizer.utils.exception as e
from opytimizer.core import Optimizer
from opytimizer.core.function import Function
from opytimizer.core.space import Space
from opytimizer.utils import logging

logger = logging.get_logger(__name__)


class WDO(Optimizer):
    """A WDO class, inherited from Optimizer.

    This is the designed class to define WDO-related
    variables and methods.

    References:
        Z. Bayraktar et al. The wind driven optimization technique and its application in electromagnetics.
        IEEE transactions on antennas and propagation (2013).

    """

    def __init__(self, params: Optional[Dict[str, Any]]=None) -> None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.

        """
        # Call parent class initializer
        super().__init__(params)

        # Maximum velocity
        v_max = params.get('v_max', 0.3) if params else 0.3
        self.v_max = v_max

        # Friction coefficient
        alpha = params.get('alpha', 0.7) if params else 0.7
        self.alpha = alpha

        # Gravitational force coefficient
        g = params.get('g', 0.05) if params else 0.05
        self.g = g

        # Coriolis force
        c = params.get('c', 0.1) if params else 0.1
        self.c = c

        # Pressure constant
        RT = params.get('RT', 0.1) if params else 0.1
        self.RT = RT

    @property
    def v_max(self) -> float:
        """Maximum velocity."""

        return self._v_max

    @v_max.setter
    def v_max(self, v_max: float) -> None:
        if not isinstance(v_max, (float, int)):
            raise e.TypeError("`v_max` should be a float or integer")
        if v_max < 0:
            raise e.ValueError("`v_max` should be >= 0")

        self._v_max = v_max

    @property
    def alpha(self) -> float:
        """Friction coefficient."""

        return self._alpha

    @alpha.setter
    def alpha(self, alpha: float) -> None:
        if not isinstance(alpha, (float, int)):
            raise e.TypeError("`alpha` should be a float or integer")
        if alpha < 0 or alpha > 1:
            raise e.ValueError("`alpha` should be between 0 and 1")

        self._alpha = alpha

    @property
    def g(self) -> float:
        """Gravitational force coefficient."""

        return self._g

    @g.setter
    def g(self, g: float) -> None:
        if not isinstance(g, (float, int)):
            raise e.TypeError("`g` should be a float or integer")
        if g < 0:
            raise e.ValueError("`g` should be >= 0")

        self._g = g

    @property
    def c(self) -> float:
        """Coriolis force."""

        return self._c

    @c.setter
    def c(self, c: float) -> None:
        if not isinstance(c, (float, int)):
            raise e.TypeError("`c` should be a float or integer")
        if c < 0:
            raise e.ValueError("`c` should be >= 0")

        self._c = c

    @property
    def RT(self) -> float:
        """Pressure constant."""

        return self._RT

    @RT.setter
    def RT(self, RT: float) -> None:
        if not isinstance(RT, (float, int)):
            raise e.TypeError("`RT` should be a float or integer")
        if RT < 0:
            raise e.ValueError("`RT` should be >= 0")

        self._RT = RT

    @property
    def velocity(self) -> np.ndarray:
        """Array of velocities."""

        return self._velocity

    @velocity.setter
    def velocity(self, velocity: np.ndarray) -> None:
        if not isinstance(velocity, np.ndarray):
            raise e.TypeError("`velocity` should be a numpy array")

        self._velocity = velocity

    def compile(self, space: Space) -> None:
        """Compiles additional information that is used by this optimizer.

        Args:
            space: A Space object containing meta-information.

        """

        self.velocity = np.zeros(
            (space.n_agents, space.n_variables, space.n_dimensions)
        )

    def update(self, space: Space, function: Function) -> None:
        """Wraps Wind Driven Optimization over all agents and variables.

        Args:
            space: Space containing agents and update-related information.
            function: A function object.

        """

        for i, agent in enumerate(space.agents):
            index = r.generate_integer_random_number(0, len(space.agents))

            # Updates velocity (eq. 15)
            self.velocity[i] = (
                (1 - self.alpha) * self.velocity[i]
                - self.g * agent.position
                + (
                    self.RT
                    * np.abs(1 / (index + 1) - 1)
                    * (space.best_agent.position - agent.position)
                )
                + (self.c * self.velocity[index] / (index + 1))
            )

            self.velocity = np.clip(self.velocity, -self.v_max, self.v_max)

            # Updates agent's position (eq. 16)
            agent.position += self.velocity[i]
            agent.clip_by_bound()

            agent.fit = function(agent.position)
