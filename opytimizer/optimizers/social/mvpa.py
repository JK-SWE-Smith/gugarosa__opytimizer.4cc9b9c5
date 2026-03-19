"""Most Valuable Player Algorithm.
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


class MVPA(Optimizer):
    """A MVPA class, inherited from Optimizer.

    This is the designed class to define MVPA-related
    variables and methods.

    References:
        H. Bouchekara. Most Valuable Player Algorithm: a novel optimization algorithm inspired from sport.
        Operational Research (2017).

    """

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.

        """

        logger.info("Overriding class: Optimizer -> MVPA.")

        super(MVPA, self).__init__()

        self.n_teams = 4

        self.build(params)

        logger.info("Class overrided.")

    @property
    def n_teams(self) -> int:
        """Maximum number of teams."""

        return self._n_teams

    @n_teams.setter
    def n_teams(self, n_teams: int) -> None:
        if not isinstance(n_teams, int):
            raise e.TypeError("`n_teams` should be an integer")
        if n_teams < 1:
            raise e.ValueError("`n_teams` should be > 0")

        self._n_teams = n_teams

    @property
    def n_p(self) -> int:
        """Number of players per team."""

        return self._n_p

    @n_p.setter
    def n_p(self, n_p: int) -> None:
        if not isinstance(n_p, int):
            raise e.TypeError("`n_p` should be an integer")
        if n_p < 1:
            raise e.ValueError("`n_p` should be > 0")

        self._n_p = n_p

    def compile(self, space: Space) -> None:
        """Compiles additional information that is used by this optimizer.

        Args:
            space: A Space object containing meta-information.

        """

        self.n_p = space.n_agents // self.n_teams

    def _get_agents_from_team(self, agents: List[Agent], index: int) -> List[Agent]:
        """Gets a set of agents from a specified team.

        Args:
            agents: List of agents.
            index: Index of team.

        Returns:
            (List[Agent]): A sorted list of agents that belongs to the specified team.

        """

        start, end = index * self.n_p, (index + 1) * self.n_p

        if (index + 1) == self.n_teams:
            return sorted(agents[start:], key=lambda x: x.fit)

        return sorted(agents[start:end], key=lambda x: x.fit)

    def update(self, space: Space, function: Function) ->None:
        """Wraps Most Valuable Player Algorithm over all agents and variables.

        Args:
            space: Space containing agents and update-related information.
            function: A Function object that will be used as the objective function.

        """
        # For each team
        for t in range(self.n_teams):
            # Get agents from this team, sorted by fitness (best first)
            team_agents = self._get_agents_from_team(space.agents, t)
        
            # The first agent is the MVP (most valuable player)
            mvp = team_agents[0]
        
            # Update other agents in the team based on their position relative to the MVP
            for agent in team_agents[1:]:
                for j in range(agent.n_variables):
                    # Calculate new position using random movement towards MVP
                    r1 = r.generate_uniform_random_number()
                    r2 = r.generate_uniform_random_number()
                
                    # Update position based on MVP with random exploration
                    new_position = agent.position[j] + r1 * (mvp.position[j] - agent.position[j]) + r2 * (r.generate_uniform_random_number() - 0.5)
                
                    # Check bounds
                    if new_position < space.lower_bound[j]:
                        new_position = space.lower_bound[j]
                    elif new_position > space.upper_bound[j]:
                        new_position = space.upper_bound[j]
                
                    agent.position[j] = new_position
            
                # Update agent fitness
                agent.fit = function(agent.position)
