"""Aquila Optimizer.
"""

import copy
from typing import Any, Dict, Optional

import numpy as np

import opytimizer.math.distribution as d
import opytimizer.math.random as r
import opytimizer.utils.exception as e
from opytimizer.core import Optimizer
from opytimizer.core.function import Function
from opytimizer.core.space import Space
from opytimizer.utils import logging

logger = logging.get_logger(__name__)


class AO(Optimizer):
    """An AO class, inherited from Optimizer.

    This is the designed class to define AO-related
    variables and methods.

    References:
        L. Abualigah et al. Aquila Optimizer: A novel meta-heuristic optimization Algorithm.
        Computers & Industrial Engineering (2021).

    """

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.

        """

        logger.info("Overriding class: Optimizer -> AO.")

        super(AO, self).__init__()

        self.alpha = 0.1
        self.delta = 0.1

        self.n_cycles = 10

        self.U = 0.00565
        self.w = 0.005

        self.build(params)

        logger.info("Class overrided.")

    @property
    def alpha(self) -> float:
        """First exploitation adjustment coefficient."""

        return self._alpha

    @alpha.setter
    def alpha(self, alpha: float) -> None:
        if not isinstance(alpha, (float, int)):
            raise e.TypeError("`alpha` should be a float or integer")
        if alpha < 0:
            raise e.ValueError("`alpha` should be >= 0")

        self._alpha = alpha

    @property
    def delta(self) -> float:
        """Second exploitation adjustment coefficient."""

        return self._delta

    @delta.setter
    def delta(self, delta: float) -> None:
        if not isinstance(delta, (float, int)):
            raise e.TypeError("`delta` should be a float or integer")
        if delta < 0:
            raise e.ValueError("`delta` should be >= 0")

        self._delta = delta

    @property
    def n_cycles(self) -> int:
        """Number of cycles."""

        return self._n_cycles

    @n_cycles.setter
    def n_cycles(self, n_cycles: int) -> None:
        if not isinstance(n_cycles, int):
            raise e.TypeError("`n_cycles` should be an integer")
        if n_cycles <= 0:
            raise e.ValueError("`n_cycles` should be > 0")

        self._n_cycles = n_cycles

    @property
    def U(self) -> float:
        """Cycle regularizer."""

        return self._U

    @U.setter
    def U(self, U: float) -> None:
        if not isinstance(U, (float, int)):
            raise e.TypeError("`U` should be a float or integer")
        if U < 0:
            raise e.ValueError("`U` should be >= 0")

        self._U = U

    @property
    def w(self) -> float:
        """Angle regularizer."""

        return self._w

    @w.setter
    def w(self, w: float) -> None:
        if not isinstance(w, (float, int)):
            raise e.TypeError("`w` should be a float or integer")
        if w < 0:
            raise e.ValueError("`w` should be >= 0")

        self._w = w

    def update(self, space: Space, function: Function, iteration: int,
        n_iterations: int) ->None:
        """Wraps Aquila Optimizer over all agents and variables.

        Args:
            space: Space containing agents and update-related information.
            function: A Function object that will be used as the objective function.
            iteration: Current iteration.
            n_iterations: Maximum number of iterations.

        """
        n_agents = len(space.agents)
        n_variables = space.n_variables
        lower_bound = space.lower_bound
        upper_bound = space.upper_bound
    
        # Get the best agent
        best_agent = space.best_agent
    
        # Calculate the quality function (Q)
        Q = self.delta * (1 - iteration / (2 * n_iterations))
    
        # Calculate the spiral angle (F)
        F = self.w * iteration
    
        for i in range(n_agents):
            # Get current agent
            agent = space.agents[i]
        
            # Skip the best agent
            if i == space.agents.index(best_agent):
                continue
        
            # Generate random values
            r1 = r.generate_uniform_random_number(0, 1)
            r2 = r.generate_uniform_random_number(0, 1)
            r3 = r.generate_uniform_random_number(0, 1)
            r4 = r.generate_uniform_random_number(0, 1)
            r5 = r.generate_uniform_random_number(0, 1)
            r6 = r.generate_uniform_random_number(0, 1)
        
            if iteration <= self.n_cycles:
                # Expansion search (Exploration)
                # X(t+1) = X_best(t) * (1 - t/T) + X_mean(t) * (t/T)
                # With modifications using Q and random values
            
                # Random selection for different exploration strategies
                if r1 < 0.5:
                    # First expansion search method
                    X_new = best_agent.position * (1 - r2 * iteration / n_iterations) + \
                            best_agent.position * r2 * r3
                else:
                    # Second expansion search method
                    X_new = best_agent.position * Q * r4 - \
                            r5 * (best_agent.position * self.alpha - agent.position)
            else:
                # Narrowing search (Exploitation)
                # Spiral circular motion or elliptical motion
            
                if r1 < 0.5:
                    # First narrowing search method - Spiral
                    X_new = best_agent.position * (np.exp(F) * np.cos(2 * np.pi * F)) * \
                            r6 - r6 * (best_agent.position - agent.position)
                else:
                    # Second narrowing search method - Elliptical
                    X_new = best_agent.position * Q * np.cos(F) + \
                            self.U * r6 * (best_agent.position - agent.position)
        
            # Apply bounds and update agent
            for j in range(n_variables):
                # Clip to bounds
                if X_new[j] < lower_bound[j]:
                    X_new[j] = lower_bound[j]
                elif X_new[j] > upper_bound[j]:
                    X_new[j] = upper_bound[j]
            
                # Update agent position
                agent.position[j] = X_new[j]
        
            # Evaluate the agent
            agent.fit = function(agent.position)
        
            # Update best agent if needed
            if agent.fit < best_agent.fit:
                best_agent.position = copy.deepcopy(agent.position)
                best_agent.fit = copy.deepcopy(agent.fit)
