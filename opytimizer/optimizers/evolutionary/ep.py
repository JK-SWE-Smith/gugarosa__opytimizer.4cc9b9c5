"""Evolutionary Programming.
"""

import copy
from typing import Any, Dict, Optional

import numpy as np

import opytimizer.math.random as r
import opytimizer.utils.exception as e
from opytimizer.core import Optimizer
from opytimizer.core.agent import Agent
from opytimizer.core.function import Function
from opytimizer.core.space import Space
from opytimizer.utils import logging

logger = logging.get_logger(__name__)


class EP(Optimizer):
    """An EP class, inherited from Optimizer.

    This is the designed class to define EP-related
    variables and methods.

    References:
        A. E. Eiben and J. E. Smith. Introduction to Evolutionary Computing.
        Natural Computing Series (2013).

    """

    def __init__(self, params: Optional[Dict[str, Any]]=None) ->None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.

        """
        # Default parameters
        bout_size = params.get('bout_size', 0.05) if params else 0.05
        clip_ratio = params.get('clip_ratio', 0.05) if params else 0.05

        super().__init__(params)

        self.bout_size = bout_size
        self.clip_ratio = clip_ratio
        self.strategy = None

    @property
    def bout_size(self) ->float:
        """Size of bout during the tournament selection."""
        return self._bout_size

    @bout_size.setter
    def bout_size(self, bout_size: float) ->None:
        """TODO: Implement this function"""
        if bout_size < 0:
            raise e.ValueError("`bout_size` must be >= 0")
        self._bout_size = bout_size

    @property
    def clip_ratio(self) ->float:
        """Clipping ratio to helps the algorithm's convergence."""
        return self._clip_ratio

    @clip_ratio.setter
    def clip_ratio(self, clip_ratio: float) ->None:
        """TODO: Implement this function"""
        if clip_ratio < 0:
            raise e.ValueError("`clip_ratio` must be >= 0")
        self._clip_ratio = clip_ratio

    @property
    def strategy(self) ->np.ndarray:
        """Array of strategies."""
        return self._strategy

    @strategy.setter
    def strategy(self, strategy: np.ndarray) ->None:
        """TODO: Implement this function"""
        self._strategy = strategy

    def compile(self, space: Space) ->None:
        """Compiles additional information that is used by this optimizer.

        Args:
            space: A Space object containing meta-information.

        """
        # Number of agents and decision variables
        n_agents = len(space.agents)
        n_variables = space.agents[0].position.shape[0]

        # Initialize the strategy array with clip_ratio
        self.strategy = np.full((n_agents, n_variables), self.clip_ratio)

    def _mutate_parent(self, agent: Agent, index: int, function: Function
        ) ->Agent:
        """Mutates a parent into a new child (eq. 5.1).

        Args:
            agent: An agent instance to be reproduced.
            index: Index of current agent.
            function: A Function object that will be used as the objective function.

        Returns:
            (Agent): A mutated child.

        """
        # Create a deep copy of the agent
        child = copy.deepcopy(agent)

        # Get the strategy for this agent
        s = self.strategy[index]

        # Generate Gaussian noise
        r1 = r.generate_gaussian_random_number(0, 1, size=agent.position.shape)

        # Apply mutation: x' = x + σ * N(0,1)
        child.position += s * r1

        # Clip the child position to the bounds
        child.position = np.clip(child.position, agent.lb, agent.ub)

        return child

    def _update_strategy(self, index: int, lower_bound: np.ndarray,
        upper_bound: np.ndarray) ->np.ndarray:
        """Updates the strategy and performs a clipping process to help its convergence (eq. 5.2).

        Args:
            index: Index of current agent.
            lower_bound: An array holding the lower bounds.
            upper_bound: An array holding the upper bounds.

        Returns:
            (np.ndarray): The updated strategy.

        """
        # Tau parameter (typically 1 / sqrt(2 * sqrt(n)))
        tau = 1 / np.sqrt(2 * np.sqrt(lower_bound.shape[0]))

        # Get current strategy
        s = self.strategy[index]

        # Generate Gaussian noise
        r1 = r.generate_gaussian_random_number(0, 1, size=s.shape)
        r2 = r.generate_gaussian_random_number(0, 1, size=s.shape)

        # Update strategy: σ' = σ * exp(τ * N(0,1) + τ' * N(0,1))
        # where τ' = 1 / sqrt(2 * n)
        tau_prime = 1 / np.sqrt(2 * lower_bound.shape[0])
        s = s * np.exp(tau * r1 + tau_prime * r2)

        # Clip the strategy to [clip_ratio, 1.0] to help convergence
        s = np.clip(s, self.clip_ratio, 1.0)

        return s

    def update(self, space: Space, function: Function) ->None:
        """Wraps Evolutionary Programming over all agents and variables.

        Args:
            space: Space containing agents and update-related information.
            function: A Function object that will be used as the objective function.

        """
        # Retrieve agents and number of agents
        agents = space.agents
        n_agents = len(agents)

        # Calculate number of wins needed (tournament size)
        n_win = int(self.bout_size * n_agents)

        # Iterate through all agents
        for i in range(n_agents):
            # Update the strategy for current agent
            child_strategy = self._update_strategy(
                i, agents[i].lb, agents[i].ub)

            # Create a child through mutation
            child = self._mutate_parent(agents[i], i, function)

            # Evaluate the child
            child.fit = function(child.position)

            # Tournament selection: count wins against random agents
            wins = 0
            for _ in range(n_win):
                # Select a random opponent
                k = r.generate_integer_random_number(0, n_agents)

                # If child has better fitness, increment wins
                if child.fit < agents[k].fit:
                    wins += 1

            # If child wins more than half the bouts, replace parent
            if wins > n_win / 2:
                agents[i].position = child.position
                agents[i].fit = child.fit
                self.strategy[i] = child_strategy
