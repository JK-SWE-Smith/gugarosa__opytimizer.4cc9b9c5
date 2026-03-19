"""Simulated Annealing.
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


class SA(Optimizer):
    """A SA class, inherited from Optimizer.

    This is the designed class to define SA-related
    variables and methods.

    References:
        A. Khachaturyan, S. Semenovsovskaya and B. Vainshtein.
        The thermodynamic approach to the structure analysis of crystals.
        Acta Crystallographica (1981).

    """

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.

        """

        logger.info("Overriding class: Optimizer -> SA.")

        super(SA, self).__init__()

        self.T = 100
        self.beta = 0.999

        self.build(params)

        logger.info("Class overrided.")

    @property
    def T(self) -> float:
        """System's temperature."""

        return self._T

    @T.setter
    def T(self, T: float) -> None:
        if not isinstance(T, (float, int)):
            raise e.TypeError("`T` should be a float or integer")
        if T < 0:
            raise e.ValueError("`T` should be >= 0")

        self._T = T

    @property
    def beta(self) -> float:
        """Temperature decay."""

        return self._beta

    @beta.setter
    def beta(self, beta: float) -> None:
        if not isinstance(beta, (float, int)):
            raise e.TypeError("`beta` should be a float or integer")
        if beta < 0:
            raise e.ValueError("`beta` should be >= 0")

        self._beta = beta

    def update(self, space: Space, function: Function) -> None:
        """Wraps Simulated Annealing over all agents and variables.

        Args:
            space: Space containing agents and update-related information.
            function: A function object.

        """
        for agent in space.agents:
            # Generate a neighbor position by adding random perturbation
            r1 = r.generate_uniform_random_number(-1, 1, size=agent.position.shape)
        
            # Calculate step size (10% of the search range)
            step_size = (space.upper_bound - space.lower_bound) * 0.1
        
            # Generate neighbor candidate
            neighbor_position = agent.position + r1 * step_size
        
            # Clip to search space bounds
            neighbor_position = np.clip(neighbor_position, space.lower_bound, space.upper_bound)
        
            # Evaluate the neighbor
            neighbor_fit = function(neighbor_position)
        
            # Calculate the change in fitness (for minimization)
            delta = neighbor_fit - agent.fit
        
            # Acceptance criterion: accept if better, or with probability exp(-delta/T) if worse
            if delta < 0 or r.generate_uniform_random_number() < np.exp(-delta / self.T):
                agent.position = neighbor_position
                agent.fit = neighbor_fit
    
        # Cool down the temperature
        self.T *= self.beta
