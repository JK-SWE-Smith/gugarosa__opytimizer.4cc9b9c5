"""Black Widow Optimization.
"""

import copy
from typing import Any, Dict, Optional, Tuple

import opytimizer.math.random as r
import opytimizer.utils.exception as e
from opytimizer.core import Optimizer
from opytimizer.core.agent import Agent
from opytimizer.core.function import Function
from opytimizer.core.space import Space
from opytimizer.utils import logging

logger = logging.get_logger(__name__)


class BWO(Optimizer):
    """A BWO class, inherited from Optimizer.

    This is the designed class to define BWO-related
    variables and methods.

    References:
        V. Hayyolalam and A. Kazem.
        Black Widow Optimization Algorithm: A novel meta-heuristic approach
        for solving engineering optimization problems.
        Engineering Applications of Artificial Intelligence (2020).

    """

    def __init__(self, params: Optional[Dict[str, Any]]=None) ->None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.

        """
        # Default parameters for BWO
        pp = params.get('pp', 0.6) if params else 0.6
        cr = params.get('cr', 0.4) if params else 0.4
        pm = params.get('pm', 0.3) if params else 0.3

        # Set the parameters
        self.pp = pp
        self.cr = cr
        self.pm = pm

    @property
    def pp(self) ->float:
        """Procreating rate."""
        return self._pp

    @pp.setter
    def pp(self, pp: float) ->None:
        """TODO: Implement this function"""
        if pp < 0 or pp > 1:
            raise e.ValueError("'pp' must be between 0 and 1")
        self._pp = pp

    @property
    def cr(self) ->float:
        """Cannibalism rate."""
        return self._cr

    @cr.setter
    def cr(self, cr: float) ->None:
        """TODO: Implement this function"""
        if cr < 0 or cr > 1:
            raise e.ValueError("'cr' must be between 0 and 1")
        self._cr = cr

    @property
    def pm(self) ->float:
        """Mutation rate."""
        return self._pm

    @pm.setter
    def pm(self, pm: float) ->None:
        """TODO: Implement this function"""
        if pm < 0 or pm > 1:
            raise e.ValueError("'pm' must be between 0 and 1")
        self._pm = pm

    def _procreating(self, x1: Agent, x2: Agent) ->Tuple[Agent, Agent]:
        """Procreates a pair of parents into offsprings (eq. 1).

        Args:
            x1: Father to produce the offsprings.
            x2: Mother to produce the offsprings.

        Returns:
            (Tuple[Agent, Agent]): Two generated offsprings based on parents.

        """
        # Create deep copies of parents to create offsprings
        o1 = copy.deepcopy(x1)
        o2 = copy.deepcopy(x2)

        # Get the number of variables (dimensions)
        n_variables = len(x1.position)

        # Select a random crossover point (eq. 1)
        crossover_point = r.generate_integer_random_number(1, n_variables)

        # Create offspring by swapping genes after the crossover point
        o1.position[crossover_point:] = x2.position[crossover_point:].copy()
        o2.position[crossover_point:] = x1.position[crossover_point:].copy()

        # Update bounds for offsprings
        o1.clip_bounds()
        o2.clip_bounds()

        return o1, o2

    def _mutation(self, alpha: Agent) ->Agent:
        """Performs the mutation over an offspring (s. 3.4).

        Args:
            alpha: Offspring to be mutated.

        Returns:
            (Agent): The mutated offspring.

        """
        # Create a deep copy of the offspring
        mutated = copy.deepcopy(alpha)

        # Get the number of variables (dimensions)
        n_variables = len(alpha.position)

        # Apply mutation based on mutation rate (section 3.4)
        for i in range(n_variables):
            if r.generate_uniform_random_number() < self.pm:
                # Replace the position with a random value within bounds
                mutated.position[i] = r.generate_uniform_random_number(
                    alpha.lower_bound[i], alpha.upper_bound[i]
                )

        # Update bounds for mutated offspring
        mutated.clip_bounds()

        return mutated

    def update(self, space: Space, function: Function) ->None:
        """Wraps Black Widow Optimization over all agents and variables.

        Args:
            space: Space containing agents and update-related information.
            function: A Function object that will be used as the objective function.

        """
        # Get the number of agents
        n_agents = len(space.agents)

        # Calculate the number of parents to procreate based on procreating rate
        n_parents = int(n_agents * self.pp)

        # Ensure at least 2 parents
        n_parents = max(2, n_parents)

        # Sort agents by fitness (lower is better)
        sorted_indices = sorted(range(n_agents), key=lambda i: space.agents[i].fit)

        # Select the best agents as parents
        parents_indices = sorted_indices[:n_parents]

        # Create offspring list
        offsprings = []

        # Procreate pairs of parents
        for i in range(0, len(parents_indices) - 1, 2):
            # Get two parents
            x1 = space.agents[parents_indices[i]]
            x2 = space.agents[parents_indices[i + 1]]

            # Procreate to get two offsprings
            o1, o2 = self._procreating(x1, x2)

            # Apply mutation to offsprings
            o1 = self._mutation(o1)
            o2 = self._mutation(o2)

            # Evaluate offsprings
            o1.fit = function(o1.position)
            o2.fit = function(o2.position)

            # Add offsprings to the list
            offsprings.append(o1)
            offsprings.append(o2)

        # Apply cannibalism - replace worst agents with better offsprings
        # Calculate number of agents to be replaced based on cannibalism rate
        n_cannibals = int(len(offsprings) * self.cr)

        # Sort offsprings by fitness (lower is better)
        offsprings.sort(key=lambda x: x.fit)

        # Sort agents by fitness (worst agents have higher index)
        worst_indices = sorted_indices[::-1]

        # Replace the worst agents with the best offsprings
        for i in range(min(n_cannibals, len(offsprings))):
            worst_agent_index = worst_indices[i]
            if offsprings[i].fit < space.agents[worst_agent_index].fit:
                space.agents[worst_agent_index] = offsprings[i]
