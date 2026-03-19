"""Moth-Flame Optimization.
"""

import copy
from typing import Any, Dict, Optional

import numpy as np

import opytimizer.math.random as rnd
import opytimizer.utils.exception as e
from opytimizer.core import Optimizer
from opytimizer.core.space import Space
from opytimizer.utils import logging

logger = logging.get_logger(__name__)


class MFO(Optimizer):
    """A MFO class, inherited from Optimizer.

    This is the designed class to define MFO-related
    variables and methods.

    References:
        S. Mirjalili. Moth-flame optimization algorithm: A novel nature-inspired heuristic paradigm.
        Knowledge-Based Systems (2015).

    """

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.

        """

        logger.info("Overriding class: Optimizer -> MFO.")

        super(MFO, self).__init__()

        self.b = 1

        self.build(params)

        logger.info("Class overrided.")

    @property
    def b(self) -> float:
        """Spiral constant."""

        return self._b

    @b.setter
    def b(self, b: float) -> None:
        if not isinstance(b, (float, int)):
            raise e.TypeError("`b` should be a float or integer")
        if b < 0:
            raise e.ValueError("`b` should be >= 0")

        self._b = b

    def update(self, space: Space, iteration: int, n_iterations: int) -> None:
        """Wraps Moth-Flame Optimization over all agents and variables.

        Args:
            space: Space containing agents and update-related information.
            iteration: Current iteration.
            n_iterations: Maximum number of iterations.

        """
        n_agents = len(space.agents)
    
        # Calculate the number of flames (decreases from n_agents to 1)
        n_flames = round(n_agents - iteration * (n_agents - 1) / n_iterations)
        n_flames = max(1, n_flames)
    
        # Sort agents by fitness (assuming minimization: lower is better)
        sorted_agents = sorted(space.agents, key=lambda x: x.fit)
    
        # Get the bounds
        lower_bound = space.lower_bound
        upper_bound = space.upper_bound
    
        # Update each moth
        for i, moth in enumerate(sorted_agents):
            # Determine which flame to follow
            flame_idx = min(i, n_flames - 1)
            flame = sorted_agents[flame_idx]
        
            # Update position for each dimension
            for j in range(moth.n_variables):
                # Calculate distance between moth and flame
                D = abs(flame.position[j] - moth.position[j])
            
                # Random parameter t in [-1, 1]
                t = rnd.generate_uniform_random_number(-1, 1)
            
                # Logarithmic spiral update: M_i = F_j + D * e^(b*t) * cos(2*pi*t)
                moth.position[j] = flame.position[j] + D * np.exp(self.b * t) * np.cos(2 * np.pi * t)
        
            # Clip to bounds
            moth.position = np.clip(moth.position, lower_bound, upper_bound)
