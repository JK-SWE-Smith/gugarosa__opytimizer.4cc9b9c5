"""Emperor Penguin Optimizer.
"""

from typing import Any, Dict, Optional

import numpy as np

import opytimizer.math.random as r
import opytimizer.utils.exception as e
from opytimizer.core import Optimizer
from opytimizer.core.space import Space
from opytimizer.utils import logging

logger = logging.get_logger(__name__)


class EPO(Optimizer):
    """An EPO class, inherited from Optimizer.

    This is the designed class to define EPO-related
    variables and methods.

    References:
        G. Dhiman and V. Kumar. Emperor penguin optimizer: A bio-inspired algorithm for engineering problems.
        Knowledge-Based Systems (2018).

    """

    def __init__(self, params: Optional[Dict[str, Any]]=None) ->None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.

        """
        super().__init__()

        # Exploration control parameter (default: 2.0)
        self.f = params.get('f', 2.0) if params else 2.0

        # Exploitation control parameter (default: 1.5)
        self.l = params.get('l', 1.5) if params else 1.5

        self._validate_parameters()

    def _validate_parameters(self) -> None:
        """Validates input parameters."""
        if self.f < 0:
            raise e.ValueError("'f' must be >= 0")
        if self.l < 0:
            raise e.ValueError("'l' must be >= 0")

    @property
    def f(self) ->float:
        """Exploration control parameter."""
        return self._f

    @f.setter
    def f(self, f: float) ->None:
        """Sets the exploration control parameter."""
        if f < 0:
            raise e.ValueError("'f' must be >= 0")
        self._f = f

    @property
    def l(self) ->float:
        """Exploitation control parameter."""
        return self._l

    @l.setter
    def l(self, l: float) ->None:
        """Sets the exploitation control parameter."""
        if l < 0:
            raise e.ValueError("'l' must be >= 0")
        self._l = l

    def update(self, space: Space, iteration: int, n_iterations: int) ->None:
        """Wraps Emperor Penguin Optimization over all agents and variables.

        Args:
            space: Space containing agents and update-related information.
            iteration: Current iteration.
            n_iterations: Maximum number of iterations.

        """
        # Calculate the temperature parameter
        T = self.f - (iteration / n_iterations) * self.f

        # Get the best agent (emperor penguin)
        best_agent = space.best_agent

        # Get the number of agents and variables
        n_agents = len(space.agents)
        n_variables = space.n_variables

        # Update each agent
        for i, agent in enumerate(space.agents):
            # Skip the best agent
            if agent == best_agent:
                continue

            for j in range(n_variables):
                # Generate random values
                R1 = r.generate_uniform_random_number()
                R2 = r.generate_uniform_random_number()

                # Calculate the new position
                # Emperor penguin position + random movement towards emperor
                new_position = best_agent.position[j] + R1 * (best_agent.position[j] - agent.position[j]) * T

                # Apply boundary constraints
                new_position = np.clip(new_position, space.agents[0].position[j], space.agents[0].position[j])

                # Update agent position
                agent.position[j] = new_position

            # Update agent fitness
            agent.fit = space.evaluate_agent(agent)
