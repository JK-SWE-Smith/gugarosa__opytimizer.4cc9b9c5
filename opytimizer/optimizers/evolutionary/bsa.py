"""Backtracking Search Optimization Algorithm.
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


class BSA(Optimizer):
    """A BSA class, inherited from Optimizer.

    This is the designed class to define BSOA-related
    variables and methods.

    References:
        P. Civicioglu. Backtracking search optimization algorithm for numerical optimization problems.
        Applied Mathematics and Computation (2013).

    """

    @property
    def F(self) -> float:
        """Experience from previous generation."""

        return self._F

    @F.setter
    def F(self, F: float) -> None:
        if not isinstance(F, (float, int)):
            raise e.TypeError("`F` should be a float or integer")

        self._F = F

    @property
    def mix_rate(self) -> int:
        """Number of non-crosses."""

        return self._mix_rate

    @mix_rate.setter
    def mix_rate(self, mix_rate: int) -> None:
        if not isinstance(mix_rate, int):
            raise e.TypeError("`mix_rate` should be an integer")
        if mix_rate < 0:
            raise e.ValueError("`mix_rate` should be > 0")

        self._mix_rate = mix_rate

    @property
    def old_agents(self) -> List[Agent]:
        """List of historical agents."""

        return self._old_agents

    @old_agents.setter
    def old_agents(self, old_agents: List[Agent]) -> None:
        if not isinstance(old_agents, list):
            raise e.TypeError("`old_agents` should be a list")

        self._old_agents = old_agents

    def compile(self, space: Space) -> None:
        """Compiles additional information that is used by this optimizer.

        Args:
            space: A Space object containing meta-information.

        """

        self.old_agents = copy.deepcopy(space.agents)

    def _permute(self, agents: List[Agent]) -> None:
        """Performs the permuting operator.

        Args:
            agents: List of agents.

        """

        a = r.generate_uniform_random_number()
        b = r.generate_uniform_random_number()

        if a < b:
            self.old_agents = copy.deepcopy(agents)

        i = r.generate_integer_random_number(high=len(agents))
        j = r.generate_integer_random_number(high=len(agents), exclude_value=i)

        self.old_agents[i], self.old_agents[j] = copy.deepcopy(
            self.old_agents[j]
        ), copy.deepcopy(self.old_agents[i])

    def update(self, space: Space, function: Function) -> None:
        """Wraps Backtracking Search Optimization Algorithm over all agents and variables.

        Args:
            space: Space containing agents and update-related information.
            function: A Function object that will be used as the objective function.

        """

        self._permute(space.agents)
        trial_agents = self._mutate(space.agents)
        self._crossover(space.agents, trial_agents)

        for (agent, trial_agent) in zip(space.agents, trial_agents):
            trial_agent.fit = function(trial_agent.position)
            if trial_agent.fit < agent.fit:
                agent.position = copy.deepcopy(trial_agent.position)
                agent.fit = copy.deepcopy(trial_agent.fit)
