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

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.

        """

        logger.info("Overriding class: Optimizer -> AIG.")

        super(AIG, self).__init__()

        self.alpha = np.pi
        self.beta = np.pi

        self.build(params)

        logger.info("Class overrided.")

    @property
    def alpha(self) -> float:
        """First maximum correction angle."""

        return self._alpha

    @alpha.setter
    @alpha.setter
    def alpha(self, alpha: float) -> None:
        if not isinstance(alpha, (float, int)):
            raise e.TypeError("`alpha` should be a float or integer")
        if alpha < 0 or alpha > np.pi * 2:
            raise e.ValueError("`alpha` should be between 0 and 2PI")

        self._alpha = alpha

    @property
    def beta(self) -> float:
        """Second maximum correction angle."""

        return self._beta

    @beta.setter
    def beta(self, beta: float) -> None:
        if not isinstance(beta, (float, int)):
            raise e.TypeError("`beta` should be a float or integer")
        if beta < 0 or beta > np.pi * 2:
            raise e.ValueError("`beta` should be between 0 and 2PI")

        self._beta = beta

    def update(self, space: Space, function: Function) -> None:
        """Wraps Algorithm of the Innovative Gunner over all agents and variables.

        Args:
            space: Space containing agents and update-related information.
            function: A Function object that will be used as the objective function.

        """
        # Get the best agent
        best_agent = space.best_agent
    
        # Loop through all agents
        for agent in space.agents:
            # Skip if this is the best agent
            if agent is best_agent:
                continue
            
            # Calculate distance to best agent
            r = np.linalg.norm(agent.position - best_agent.position)
        
            # Skip if distance is zero
            if r == 0:
                continue
        
            # Generate random values
            r1 = r.generate_uniform_random_number()
            r2 = r.generate_uniform_random_number()
        
            # Calculate fitness ratio (avoid division by zero)
            fit_ratio = agent.fit / (best_agent.fit + 1e-10)
        
            # Update angles based on random values and fitness
            alpha_new = self.alpha * r1 * (1 - fit_ratio)
            beta_new = self.beta * r2 * (1 - fit_ratio)
        
            # Get number of dimensions
            n_dims = len(agent.position)
        
            # Calculate new position
            new_position = agent.position.copy()
        
            for j in range(n_dims):
                # Calculate displacement based on dimension
                # Using the direction cosines approach for n-dimensional space
                if j % 3 == 0:
                    displacement = r * np.cos(alpha_new) * np.cos(beta_new)
                elif j % 3 == 1:
                    displacement = r * np.cos(alpha_new) * np.sin(beta_new)
                else:
                    displacement = r * np.sin(alpha_new)
            
                new_position[j] += displacement
        
            # Clip to bounds
            new_position = np.clip(new_position, space.lb, space.ub)
        
            # Evaluate new position
            new_fit = function(new_position)
        
            # Update agent if better
            if new_fit < agent.fit:
                agent.position = new_position
                agent.fit = new_fit
