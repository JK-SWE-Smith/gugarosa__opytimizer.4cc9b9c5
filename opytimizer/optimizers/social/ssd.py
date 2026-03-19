"""Social Ski Driver.
"""

import copy
import time
from typing import Any, Dict, Optional

import numpy as np

import opytimizer.math.random as r
import opytimizer.utils.exception as e
from opytimizer.core import Optimizer
from opytimizer.core.function import Function
from opytimizer.core.space import Space
from opytimizer.utils import logging

logger = logging.get_logger(__name__)


class SSD(Optimizer):
    """An SSD class, inherited from Optimizer.

    This is the designed class to define SSD-related
    variables and methods.

    References:
        A. Tharwat and T. Gabel.
        Parameters optimization of support vector machines for imbalanced data using social ski driver algorithm.
        Neural Computing and Applications (2019).

    """

    def __init__(self, params: Optional[Dict[str, Any]]=None) ->None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.

        """
        # Default parameters
        c = params.get('c', 2.0) if params else 2.0
        decay = params.get('decay', 0.9) if params else 0.9

        super().__init__(params)

        self.c = c
        self.decay = decay
        self.local_position = None
        self.velocity = None

    @property
    def c(self) ->float:
        """Exploration parameter."""
        return self._c

    @c.setter
    def c(self, c: float) ->None:
        """TODO: Implement this function"""
        self._c = c

    @property
    def decay(self) ->float:
        """Decay rate."""
        return self._decay

    @decay.setter
    def decay(self, decay: float) ->None:
        """TODO: Implement this function"""
        self._decay = decay

    @property
    def local_position(self) ->np.ndarray:
        """Array of local positions."""
        return self._local_position

    @local_position.setter
    def local_position(self, local_position: np.ndarray) ->None:
        """TODO: Implement this function"""
        self._local_position = local_position

    @property
    def velocity(self) ->np.ndarray:
        """Array of velocities."""
        return self._velocity

    @velocity.setter
    def velocity(self, velocity: np.ndarray) ->None:
        """TODO: Implement this function"""
        self._velocity = velocity

    def compile(self, space: Space) ->None:
        """Compiles additional information that is used by this optimizer.

        Args:
            space: A Space object containing meta-information.

        """
        # Initialize local_position array with the same shape as agents
        self.local_position = copy.deepcopy(space.agents)
        # Initialize velocity array with the same shape as agents
        self.velocity = [np.zeros(agent.position.shape) for agent in space.agents]

        # Call parent compile method
        super().compile(space)

    def _mean_global_solution(self, alpha: np.ndarray, beta: np.ndarray,
        gamma: np.ndarray) ->np.ndarray:
        """Calculates the mean global solution (eq. 9).

        Args:
            alpha: 1st agent's current position.
            beta: 2nd agent's current position.
            gamma: 3rd agent's current position.

        Returns:
            (np.ndarray): Mean global solution.

        """
        # Mean of three best solutions (eq. 9)
        return (alpha + beta + gamma) / 3

    def _update_position(self, position: np.ndarray, index: int) ->np.ndarray:
        """Updates a particle position (eq. 10).

        Args:
            position: Agent's current position.
            index: Index of current agent.

        Returns:
            (np.ndarray): A new position.

        """
        # New position = current position + velocity (eq. 10)
        return position + self.velocity[index]

    def _update_velocity(self, position: np.ndarray, mean: np.ndarray,
        index: int) ->np.ndarray:
        """Updates a particle velocity (eq. 11).

        Args:
            position: Agent's current position.
            mean: Mean global best position.
            index: Index of current agent.

        Returns:
            (np.ndarray): A new velocity.

        """
        # Generate random numbers
        r1 = r.generate_uniform_random_number()
        r2 = r.generate_uniform_random_number()

        # Velocity update (eq. 11)
        # v(t+1) = c * v(t) + r1 * (mean - x(t)) + r2 * (local_best - x(t))
        new_velocity = (self.c * self.velocity[index] + 
                        r1 * (mean - position) + 
                        r2 * (self.local_position[index].position - position))

        return new_velocity

    def evaluate(self, space: Space, function: Function) ->None:
        """Evaluates the search space according to the objective function.

        Args:
            space: A Space object that will be evaluated.
            function: A Function object that will be used as the objective function.

        """
        # Evaluate each agent
        for agent in space.agents:
            # Compute agent fitness
            agent.fit = function(agent.position)

            # Update local position if current position is better
            if agent.fit < agent.best_fit:
                agent.best_position = copy.deepcopy(agent.position)
                agent.best_fit = copy.deepcopy(agent.fit)

        # Get the best three agents
        sorted_agents = sorted(space.agents, key=lambda x: x.fit)
        alpha = sorted_agents[0]
        beta = sorted_agents[1] if len(sorted_agents) > 1 else sorted_agents[0]
        gamma = sorted_agents[2] if len(sorted_agents) > 2 else sorted_agents[0]

        # Update global best
        if alpha.fit < space.best_agent.fit:
            space.best_agent = copy.deepcopy(alpha)

        # Update local positions for all agents
        for i, agent in enumerate(space.agents):
            if agent.fit < self.local_position[i].best_fit:
                self.local_position[i].best_position = copy.deepcopy(agent.position)
                self.local_position[i].best_fit = copy.deepcopy(agent.fit)

    def update(self, space: Space, function: Function) ->None:
        """Wraps Social Ski Driver over all agents and variables.

        Args:
            space: Space containing agents and update-related information.
            function: A Function object that will be used as the objective function.

        """
        # Get the best three agents for mean calculation
        sorted_agents = sorted(space.agents, key=lambda x: x.fit)
        alpha = sorted_agents[0]
        beta = sorted_agents[1] if len(sorted_agents) > 1 else sorted_agents[0]
        gamma = sorted_agents[2] if len(sorted_agents) > 2 else sorted_agents[0]

        # Calculate mean global solution
        mean = self._mean_global_solution(alpha.best_position, beta.best_position, gamma.best_position)

        # Update each agent
        for i, agent in enumerate(space.agents):
            # Update velocity
            self.velocity[i] = self._update_velocity(agent.position, mean, i)

            # Update position
            agent.position = self._update_position(agent.position, i)

        # Apply decay to exploration parameter
        self.c *= self.decay
