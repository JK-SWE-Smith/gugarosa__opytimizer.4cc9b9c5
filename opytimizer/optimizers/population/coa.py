"""Coyote Optimization Algorithm.
"""

import copy
from typing import Any, Dict, List, Optional

import numpy as np

import opytimizer.math.random as r
import opytimizer.utils.exception as e
from opytimizer.core import Optimizer
from opytimizer.core.agent import Agent
from opytimizer.core.function import Function
from opytimizer.core.space import Space
from opytimizer.utils import logging

logger = logging.get_logger(__name__)


class COA(Optimizer):
    """A COA class, inherited from Optimizer.

    This is the designed class to define COA-related
    variables and methods.

    References:
        J. Pierezan and L. Coelho. Coyote Optimization Algorithm: A New Metaheuristic for Global Optimization Problems.
        IEEE Congress on Evolutionary Computation (2018).

    """

    def __init__(self, params: Optional[Dict[str, Any]]=None) ->None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.

        """
        super().__init__()

        # Number of packs
        self.n_p = params.get('n_p', 5)

        # Number of coyotes per pack
        self.n_c = params.get('n_c', 5)

        self.compile(space=None)

    @property
    def n_p(self) ->int:
        """Number of packs."""
        return self._n_p

    @n_p.setter
    def n_p(self, n_p: int) ->None:
        """Setter for number of packs."""
        if n_p < 1:
            raise e.ValueError("'n_p' must be > 0")
        self._n_p = n_p

    @property
    def n_c(self) ->int:
        """Number of coyotes per pack."""
        return self._n_c

    @n_c.setter
    def n_c(self, n_c: int) ->None:
        """Setter for number of coyotes per pack."""
        if n_c < 1:
            raise e.ValueError("'n_c' must be > 0")
        self._n_c = n_c

    def compile(self, space: Space) ->None:
        """Compiles additional information that is used by this optimizer.

        Args:
            space: A Space object containing meta-information.

        """
        # Total number of coyotes should be n_p * n_c
        if space.n_agents != self.n_p * self.n_c:
            raise e.SizeError(
                f"Total number of agents ({space.n_agents}) must be equal to n_p * n_c ({self.n_p * self.n_c})"
            )

        # Create an array to hold the pack index for each coyote
        self.pack_indices = np.zeros(space.n_agents, dtype=int)

        # Assign coyotes to packs
        for i in range(space.n_agents):
            self.pack_indices[i] = i // self.n_c

    def _get_agents_from_pack(self, agents: List[Agent], index: int) ->List[
        Agent]:
        """Gets a set of agents from a specified pack.

        Args:
            agents: List of agents.
            index: Index of pack.

        Returns:
            (List[Agent]): A sorted list of agents that belongs to the specified pack.

        """
        # Get agents that belong to the specified pack
        pack_agents = [agents[i] for i in range(len(agents)) if self.pack_indices[i] == index]

        # Sort by fitness (best first)
        pack_agents.sort(key=lambda x: x.fit)

        return pack_agents

    def _transition_packs(self, agents: List[Agent]) ->None:
        """Transits coyotes between packs (eq. 4).

        Args:
            agents: List of agents.

        """
        n_agents = len(agents)

        # For each coyote, try to transition to another pack
        for i in range(n_agents):
            # Generate random probability
            probs = r.generate_uniform_random_number(2, 1)

            # If probability is less than 1/NC (eq. 4), transition to another pack
            if probs[0] < 1.0 / self.n_c:
                # Select a different pack
                old_pack = self.pack_indices[i]
                new_pack = old_pack

                while new_pack == old_pack:
                    new_pack = r.generate_integer_random_number(0, self.n_p)

                # Move coyote to new pack
                self.pack_indices[i] = new_pack

    def update(self, space: Space, function: Function) ->None:
        """Wraps Coyote Optimization Algorithm over all agents and variables.

        Args:
            space: Space containing agents and update-related information.
            function: A Function object that will be used as the objective function.

        """
        n_agents = space.n_agents
        n_variables = space.n_variables
        lower_bound = space.agents[0].position.lower_bound
        upper_bound = space.agents[0].position.upper_bound

        # Iterate over packs
        for p in range(self.n_p):
            # Get agents from current pack
            pack_agents = self._get_agents_from_pack(space.agents, p)

            # Get the alpha (best) coyote of the pack
            alpha = pack_agents[0]

            # Get the best coyote ever (global best)
            best_agent = min(space.agents, key=lambda x: x.fit)

            # Iterate over coyotes in the pack
            for agent in pack_agents:
                # Get the index of this agent in the space.agents list
                idx = space.agents.index(agent)

                # Calculate new position (hunting)
                # Eq. 5: social organization
                # Eq. 6: cultural tendency
                # Eq. 7: environmental factor

                # Generate random numbers for the three components
                r1 = r.generate_uniform_random_number(n_variables, 1)
                r2 = r.generate_uniform_random_number(n_variables, 1)
                r3 = r.generate_uniform_random_number(n_variables, 1)

                # Social organization (alpha influence)
                social = r1 * (alpha.position - agent.position)

                # Cultural tendency (best ever influence)
                cultural = r2 * (best_agent.position - agent.position)

                # Environmental factor (random movement)
                environmental = r3 * (r.generate_uniform_random_number(n_variables, 1) * (upper_bound - lower_bound) + lower_bound)

                # New position = current + social + cultural + environmental (scaled)
                new_position = agent.position + social + cultural + environmental

                # Clip to bounds
                new_position = np.clip(new_position, lower_bound, upper_bound)

                # Update agent position
                agent.position = new_position

                # Evaluate fitness
                agent.fit = function(agent.position)

        # Apply pack transition (eq. 4)
        self._transition_packs(space.agents)
