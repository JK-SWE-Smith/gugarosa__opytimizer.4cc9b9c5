"""Henry Gas Solubility Optimization.
"""

from typing import Any, Dict, Optional

import numpy as np

import opytimizer.math.general as g
import opytimizer.math.random as r
import opytimizer.utils.exception as e
from opytimizer.core import Optimizer
from opytimizer.core.agent import Agent
from opytimizer.core.function import Function
from opytimizer.core.space import Space
from opytimizer.utils import logging

logger = logging.get_logger(__name__)


class HGSO(Optimizer):
    """An HGSO class, inherited from Optimizer.

    This is the designed class to define HGSO-related
    variables and methods.

    References:
        F. Hashim et al. Henry gas solubility optimization: A novel physics-based algorithm.
        Future Generation Computer Systems (2019).

    """

    def __init__(self, params: Optional[Dict[str, Any]]=None) ->None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.

        """
        # Default parameters for HGSO
        n_clusters = params.get('n_clusters', 2) if params else 2
        l1 = params.get('l1', 1.0) if params else 1.0
        l2 = params.get('l2', 1) if params else 1
        l3 = params.get('l3', 1.0) if params else 1.0
        alpha = params.get('alpha', 1.0) if params else 1.0
        beta = params.get('beta', 1.0) if params else 1.0
        K = params.get('K', 1.0) if params else 1.0

        super().__init__(params)

        self.n_clusters = n_clusters
        self.l1 = l1
        self.l2 = l2
        self.l3 = l3
        self.alpha = alpha
        self.beta = beta
        self.K = K

        self.coefficient = None
        self.pressure = None
        self.constant = None

    @property
    def n_clusters(self) ->int:
        """Number of clusters."""
        return self._n_clusters

    @n_clusters.setter
    def n_clusters(self, n_clusters: int) ->None:
        """TODO: Implement this function"""
        if n_clusters <= 0:
            raise e.ValueError("'n_clusters' must be > 0")
        self._n_clusters = n_clusters

    @property
    def l1(self) ->float:
        """Henry's coefficient constant."""
        return self._l1

    @l1.setter
    def l1(self, l1: float) ->None:
        """TODO: Implement this function"""
        if l1 < 0:
            raise e.ValueError("'l1' must be >= 0")
        self._l1 = l1

    @property
    def l2(self) ->int:
        """Partial pressure constant."""
        return self._l2

    @l2.setter
    def l2(self, l2: int) ->None:
        """TODO: Implement this function"""
        if l2 < 0:
            raise e.ValueError("'l2' must be >= 0")
        self._l2 = l2

    @property
    def l3(self) ->float:
        """Constant."""
        return self._l3

    @l3.setter
    def l3(self, l3: float) ->None:
        """TODO: Implement this function"""
        if l3 < 0:
            raise e.ValueError("'l3' must be >= 0")
        self._l3 = l3

    @property
    def alpha(self) ->float:
        """Influence of gases."""
        return self._alpha

    @alpha.setter
    def alpha(self, alpha: float) ->None:
        """TODO: Implement this function"""
        if alpha < 0:
            raise e.ValueError("'alpha' must be >= 0")
        self._alpha = alpha

    @property
    def beta(self) ->float:
        """Gas constant."""
        return self._beta

    @beta.setter
    def beta(self, beta: float) ->None:
        """TODO: Implement this function"""
        if beta < 0:
            raise e.ValueError("'beta' must be >= 0")
        self._beta = beta

    @property
    def K(self) ->float:
        """Solubility constant."""
        return self._K

    @K.setter
    def K(self, K: float) ->None:
        """TODO: Implement this function"""
        if K < 0:
            raise e.ValueError("'K' must be >= 0")
        self._K = K

    @property
    def coefficient(self) ->np.ndarray:
        """Array of coefficients."""
        return self._coefficient

    @coefficient.setter
    def coefficient(self, coefficient: np.ndarray) ->None:
        """TODO: Implement this function"""
        self._coefficient = coefficient

    @property
    def pressure(self) ->np.ndarray:
        """Array of pressures."""
        return self._pressure

    @pressure.setter
    def pressure(self, pressure: np.ndarray) ->None:
        """TODO: Implement this function"""
        self._pressure = pressure

    @property
    def constant(self) ->np.ndarray:
        """Array of constants."""
        return self._constant

    @constant.setter
    def constant(self, constant: np.ndarray) ->None:
        """TODO: Implement this function"""
        self._constant = constant

    def compile(self, space: Space) ->None:
        """Compiles additional information that is used by this optimizer.

        Args:
            space: A Space object containing meta-information.

        """
        # Number of agents
        n_agents = len(space.agents)

        # Initialize the coefficient array
        self.coefficient = r.generate_uniform_random_number(
            size=(self.n_clusters,))

        # Initialize the pressure array
        self.pressure = r.generate_uniform_random_number(
            size=(self.n_clusters,))

        # Initialize the constant array
        self.constant = r.generate_uniform_random_number(
            size=(self.n_clusters, n_agents))

    def _update_position(self, agent: Agent, cluster_agent: Agent,
        best_agent: Agent, solubility: float) ->np.ndarray:
        """Updates the position of a single gas (eq. 10).

        Args:
            agent: Current agent.
            cluster_agent: Best cluster's agent.
            best_agent: Best agent.
            solubility: Solubility for current agent.

        Returns:
            (np.ndarray): An updated position.

        """
        # Get random values for the update
        r1 = r.generate_uniform_random_number()
        r2 = r.generate_uniform_random_number()
        r3 = r.generate_uniform_random_number()
        r4 = r.generate_uniform_random_number()

        # Calculate the updated position based on eq. 10
        # The formula involves Henry's law and gas solubility concepts
        new_position = np.zeros(agent.position.shape)

        for i in range(len(agent.position)):
            # First term: best agent influence
            if r1 < 0.5:
                new_position[i] = best_agent.position[i] + \
                    r2 * (cluster_agent.position[i] - r3 * agent.position[i])
            else:
                # Second term: solubility-based movement
                new_position[i] = agent.position[i] + \
                    r2 * (best_agent.position[i] - agent.position[i]) * solubility

        return new_position

    def update(self, space: Space, function: Function, iteration: int,
        n_iterations: int) ->None:
        """Wraps Henry Gas Solubility Optimization over all agents and variables.

        Args:
            space: Space containing agents and update-related information.
            function: A Function object that will be used as the objective function.
            iteration: Current iteration.
            n_iterations: Maximum number of iterations.

        """
        # Calculate the current iteration fraction
        t = iteration / n_iterations

        # Update the Henry's coefficient (l1) over iterations
        l1_t = self.l1 * np.exp(-t)

        # Update the partial pressure (l2) over iterations
        l2_t = self.l2 * np.exp(-(t / self.l3))

        # Get the number of agents
        n_agents = len(space.agents)

        # Calculate cluster size
        cluster_size = n_agents // self.n_clusters

        # Find the best agent
        best_agent = min(space.agents, key=lambda a: a.fit)

        # Update each cluster
        for c in range(self.n_clusters):
            # Calculate cluster indices
            start_idx = c * cluster_size
            end_idx = start_idx + cluster_size if c < self.n_clusters - 1 else n_agents

            # Get the cluster agents
            cluster_agents = space.agents[start_idx:end_idx]

            # Find the best agent in this cluster
            cluster_best = min(cluster_agents, key=lambda a: a.fit)

            # Update the coefficient for this cluster
            self.coefficient[c] = l1_t * self.coefficient[c]

            # Update the pressure for this cluster
            self.pressure[c] = l2_t * self.pressure[c]

            # Calculate solubility for each agent in the cluster
            for agent in cluster_agents:
                # Calculate solubility using Henry's law: S = kH * P
                # where kH is the Henry's coefficient and P is the partial pressure
                solubility = self.K * self.coefficient[c] * self.pressure[c]

                # Update position
                new_position = self._update_position(
                    agent, cluster_best, best_agent, solubility)

                # Check if new position is within bounds
                new_position = np.clip(new_position, space.lb, space.ub)

                # Update agent position
                agent.position = new_position

                # Evaluate the agent
                agent.fit = function(agent.position)
