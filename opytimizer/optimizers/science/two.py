"""Tug Of War Optimization.
"""

import copy
from typing import Any, Dict, List, Optional

import numpy as np

import opytimizer.math.random as r
import opytimizer.utils.constant as c
import opytimizer.utils.exception as e
from opytimizer.core import Optimizer
from opytimizer.core.agent import Agent
from opytimizer.core.function import Function
from opytimizer.core.space import Space
from opytimizer.utils import logging

logger = logging.get_logger(__name__)


class TWO(Optimizer):
    """A TWO class, inherited from Optimizer.

    This is the designed class to define TWO-related
    variables and methods.

    References:
        A. Kaveh. Tug of War Optimization.
        Advances in Metaheuristic Algorithms for Optimal Design of Structures (2016).

    """

    def __init__(self, params: Optional[Dict[str, Any]]=None) -> None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.

        """
        # Default parameters for TWO
        mu_s = params.get('mu_s', 0.9) if params else 0.9
        mu_k = params.get('mu_k', 0.1) if params else 0.1
        delta_t = params.get('delta_t', 1.0) if params else 1.0
        alpha = params.get('alpha', 0.5) if params else 0.5
        beta = params.get('beta', 0.5) if params else 0.5

        # Call parent class initializer
        super().__init__(params)

        # Set private attributes for parameters
        self._mu_s = mu_s
        self._mu_k = mu_k
        self._delta_t = delta_t
        self._alpha = alpha
        self._beta = beta

    @property
    def mu_s(self) -> float:
        """Static friction coefficient."""
        return self._mu_s

    @mu_s.setter
    def mu_s(self, mu_s: float) -> None:
        """Set static friction coefficient."""
        # Validate that mu_s is positive
        if mu_s < 0:
            raise e.ValueError("'mu_s' must be positive")
        self._mu_s = mu_s

    @property
    def mu_k(self) -> float:
        """Kinematic friction coefficient."""
        return self._mu_k

    @mu_k.setter
    def mu_k(self, mu_k: float) -> None:
        """Set kinematic friction coefficient."""
        # Validate that mu_k is positive
        if mu_k < 0:
            raise e.ValueError("'mu_k' must be positive")
        self._mu_k = mu_k

    @property
    def delta_t(self) -> float:
        """Time displacement."""
        return self._delta_t

    @delta_t.setter
    def delta_t(self, delta_t: float) -> None:
        """Set time displacement."""
        # Validate that delta_t is positive
        if delta_t < 0:
            raise e.ValueError("'delta_t' must be positive")
        self._delta_t = delta_t

    @property
    def alpha(self) -> float:
        """Speed constant."""
        return self._alpha

    @alpha.setter
    def alpha(self, alpha: float) -> None:
        """Set speed constant."""
        # Validate that alpha is in valid range
        if alpha < 0 or alpha > 1:
            raise e.ValueError("'alpha' must be between 0 and 1")
        self._alpha = alpha

    @property
    def beta(self) -> float:
        """Scaling factor."""
        return self._beta

    @beta.setter
    def beta(self, beta: float) -> None:
        """Set scaling factor."""
        # Validate that beta is positive
        if beta < 0:
            raise e.ValueError("'beta' must be positive")
        self._beta = beta

    def _constraint_handle(self, agents: List[Agent], best_agent: Agent,
        function: Function, iteration: int) -> None:
        """Performs the constraint handling procedure (eq. 11).

        Args:
            agents (list): List of agents.
            best_agent (Agent): Global best agent.
            function: A Function object that will be used as the objective function.
            iteration: Current iteration.

        """
        # Calculate penalty coefficient based on iteration
        # This increases the penalty as iterations progress
        penalty = 1.0 + iteration

        # For each agent, apply constraint handling
        for agent in agents:
            # If agent has position constraints, handle them
            if hasattr(agent, 'position') and agent.position is not None:
                # Get the bounds from the agent
                lower_bound = agent.lb if hasattr(agent, 'lb') else None
                upper_bound = agent.ub if hasattr(agent, 'ub') else None

                # Check and apply bounds constraints
                if lower_bound is not None and upper_bound is not None:
                    # Clip position to bounds
                    agent.position = np.clip(agent.position, lower_bound, upper_bound)

    def update(self, space: Space, function: Function, iteration: int,
        n_iterations: int) -> None:
        """Wraps Tug of War Optimization over all agents and variables.

        Args:
            space: Space containing agents and update-related information.
            function: A Function object that will be used as the objective function.
            iteration: Current iteration.
            n_iterations: Maximum number of iterations.

        """
        # Get the best agent from the space
        best_agent = space.best_agent

        # Get current iteration ratio (normalized)
        t = float(iteration) / float(n_iterations)

        # Calculate the acceleration coefficient that decreases over time
        # This provides exploration in early stages and exploitation later
        acc = 2.0 * (1.0 - t)

        # Update each agent based on tug of war mechanics
        for agent in space.agents:
            # Generate random numbers for the update
            r1 = r.generate_uniform_random_number(0, 1, agent.position.shape)
            r2 = r.generate_uniform_random_number(0, 1, agent.position.shape)

            # Calculate the force from the best agent (tug towards best)
            # This represents the "pull" towards the optimal solution
            force = acc * (best_agent.position - agent.position)

            # Apply static friction (threshold for movement)
            # If the force is less than static friction, no movement occurs
            friction_threshold = self._mu_s * np.abs(force)
            movement = np.where(np.abs(force) > friction_threshold, force - np.sign(force) * friction_threshold, 0)

            # Apply kinematic friction (resistance during movement)
            # This is proportional to the current velocity/direction
            friction_resistance = self._mu_k * np.sign(movement)

            # Calculate the net acceleration after friction
            net_acceleration = (movement - friction_resistance) / (1.0 + self._mu_k)

            # Update velocity using the acceleration and time step
            velocity = net_acceleration * self._delta_t

            # Apply scaling factor and random perturbation (beta controls exploration)
            # This adds diversity to the search
            perturbation = self._beta * r1 * (best_agent.position - agent.position)
            perturbation = perturbation * r2

            # Update position
            new_position = agent.position + velocity + perturbation

            # Apply bounds constraints
            new_position = np.clip(new_position, agent.lb, agent.ub)

            # Update agent position
            agent.position = new_position

            # Evaluate the agent with the new position
            agent.fit = function(agent.position)

        # Apply constraint handling
        self._constraint_handle(space.agents, best_agent, function, iteration)

        # Update space's best agent
        space.best_agent = min(space.agents, key=lambda x: x.fit)
