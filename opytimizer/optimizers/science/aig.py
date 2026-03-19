"""Algorithm of the Innovative Gunner.
"""

import copy
from typing import Any, Dict, Optional

import numpy as np

import opytimizer.math.random as r
import opytimizer.utils.exception as e
from opytimizer.core import Optimizer
from opytimizer.core.function import Function
from opytimizer.core.space import Space
from opytimizer.utils import logging

logger = logging.get_logger(__name__)


class AIG(Optimizer):
    """An AIG class, inherited from Optimizer.

    This is the designed class to define AIG-related
    variables and methods.

    References:
        P. Pijarski and P. Kacejko.
        A new metaheuristic optimization method: the algorithm of the innovative gunner (AIG).
        Engineering Optimization (2019).

    """

    def __init__(self, params: Optional[Dict[str, Any]]=None) -> None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.

        """
        super().__init__(params)

        self.alpha = params.get('alpha', 1.0) if params else 1.0
        self.beta = params.get('beta', 0.5) if params else 0.5

    @property
    def alpha(self) -> float:
        """First maximum correction angle."""
        return self._alpha

    @alpha.setter
    def alpha(self, alpha: float) -> None:
        """Setter for alpha."""
        if not isinstance(alpha, (int, float)):
            raise e.TypeError('`alpha` should be a number')
        if alpha < 0:
            raise e.ValueError('`alpha` should be >= 0')
        self._alpha = alpha

    @property
    def beta(self) -> float:
        """Second maximum correction angle."""
        return self._beta

    @beta.setter
    def beta(self, beta: float) -> None:
        """Setter for beta."""
        if not isinstance(beta, (int, float)):
            raise e.TypeError('`beta` should be a number')
        if beta < 0:
            raise e.ValueError('`beta` should be >= 0')
        self._beta = beta

    def update(self, space: Space, function: Function) -> None:
        """Wraps Algorithm of the Innovative Gunner over all agents and variables.

        Args:
            space: Space containing agents and update-related information.
            function: A Function object that will be used as the objective function.

        """
        # Get the best agent (target)
        best_agent = space.best_agent

        # Iterate over all agents
        for agent in space.agents:
            # Generate random numbers for the update
            r1 = r.generate_uniform_random_number(0, 1)
            r2 = r.generate_uniform_random_number(0, 1)

            # Calculate the direction to the target (best agent)
            direction = best_agent.position - agent.position

            # Apply the AIG formula to calculate new position
            # The formula uses correction angles (alpha and beta) to adjust the trajectory
            new_position = agent.position + self.alpha * np.sin(r1 * np.pi) * direction + self.beta * (r2 - 0.5) * direction

            # Clip the new position to the search space bounds
            new_position = np.clip(new_position, space.lb, space.ub)

            # Update agent's position
            agent.position = new_position

            # Evaluate the new position
            agent.fit = function(agent.position)
