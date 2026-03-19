"""Germinal Center Optimization.
"""

import copy
from typing import Any, Dict, List, Optional

import numpy as np

import opytimizer.math.distribution as d
import opytimizer.math.random as r
import opytimizer.utils.constant as c
import opytimizer.utils.exception as e
from opytimizer.core import Optimizer
from opytimizer.core.agent import Agent
from opytimizer.core.function import Function
from opytimizer.core.space import Space
from opytimizer.utils import logging

logger = logging.get_logger(__name__)


"""Germinal Center Optimization.
"""

import copy
from typing import Any, Dict, List, Optional

import numpy as np

import opytimizer.math.distribution as d
import opytimizer.math.random as r
import opytimizer.utils.constant as c
import opytimizer.utils.exception as e
from opytimizer.core import Optimizer
from opytimizer.core.agent import Agent
from opytimizer.core.function import Function
from opytimizer.core.space import Space
from opytimizer.utils import logging

logger = logging.get_logger(__name__)


class GCO(Optimizer):
    """A GCO class, inherited from Optimizer.

    This is the designed class to define GCO-related
    variables and methods.

    References:
        C. Villaseñor et al. Germinal center optimization algorithm.
        International Journal of Computational Intelligence Systems (2018).

    """

    def __init__(self, params: Optional[Dict[str, Any]]=None) -> None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.

        """
        super().__init__(params)

        self.CR = params.get('CR', 0.5) if params else 0.5
        self.F = params.get('F', 0.5) if params else 0.5

        self.life = None
        self.counter = None

    @property
    def CR(self) -> float:
        """Cross-ratio parameter."""
        return self._CR

    @CR.setter
    def CR(self, CR: float) -> None:
        if CR < 0 or CR > 1:
            raise e.ValueError("`CR` must be between 0 and 1")
        self._CR = CR

    @property
    def F(self) -> float:
        """Mutation factor."""
        return self._F

    @F.setter
    def F(self, F: float) -> None:
        if F < 0 or F > 1:
            raise e.ValueError("`F` must be between 0 and 1")
        self._F = F

    @property
    def life(self) -> np.ndarray:
        """Array of lives."""
        return self._life

    @life.setter
    def life(self, life: np.ndarray) -> None:
        self._life = life

    @property
    def counter(self) -> np.ndarray:
        """Array of counters."""
        return self._counter

    @counter.setter
    def counter(self, counter: np.ndarray) -> None:
        self._counter = counter

    def compile(self, space: Space) -> None:
        """Compiles additional information that is used by this optimizer.

        Args:
            space: A Space object containing meta-information.

        """
        n_agents = len(space.agents)

        self.life = np.zeros(n_agents, dtype=int)
        self.counter = np.zeros(n_agents, dtype=int)

    def _mutate_cell(self, agent: Agent, alpha: Agent, beta: Agent, gamma: Agent) -> Agent:
        """Mutates a new cell based on distinct cells (alg. 2).

        Args:
            agent: Current agent.
            alpha: 1st picked agent.
            beta: 2nd picked agent.
            gamma: 3rd picked agent.

        Returns:
            (Agent): A mutated cell.

        """
        mutant = copy.deepcopy(agent)

        n_variables = len(agent.position)
        for i in range(n_variables):
            mutant.position[i] = alpha.position[i] + self.F * (beta.position[i] - gamma.position[i])

        return mutant

    def _dark_zone(self, agents: List[Agent], function: Function) -> None:
        """Performs the dark-zone update process (alg. 1).

        Args:
            agents: List of agents.
            function: A Function object that will be used as the objective function.

        """
        n_agents = len(agents)

        for i in range(n_agents):
            # Select three distinct agents different from current
            indices = [j for j in range(n_agents) if j != i]
            selected_indices = r.generate_integer_random_indices(3, n_agents, exclude=[i])

            alpha = agents[selected_indices[0]]
            beta = agents[selected_indices[1]]
            gamma = agents[selected_indices[2]]

            # Mutate cell
            mutant = self._mutate_cell(agents[i], alpha, beta, gamma)

            # Clip the mutant position to search space bounds
            mutant.clip_limits()

            # Evaluate the mutant
            mutant.fit = function(mutant.position)

            # Selection: keep the better one
            if mutant.fit < agents[i].fit:
                agents[i].position = copy.deepcopy(mutant.position)
                agents[i].fit = copy.deepcopy(mutant.fit)
                self.counter[i] += 1
            else:
                self.life[i] -= 1

    def _light_zone(self, agents: List[Agent]) -> None:
        """Performs the light-zone update process (alg. 1).

        Args:
            agents: List of agents.

        """
        n_agents = len(agents)

        # Sort agents by fitness (best to worst)
        sorted_indices = np.argsort([agent.fit for agent in agents])

        # Light zone: selection based on affinity (fitness)
        # The best agents help guide the search
        for i in range(n_agents):
            # Select two random agents
            selected_indices = r.generate_integer_random_indices(2, n_agents)

            # Compare current agent with randomly selected ones
            # If selected agent is better, move towards it
            if agents[selected_indices[0]].fit < agents[i].fit:
                # Move towards better agent
                for j in range(len(agents[i].position)):
                    diff = agents[selected_indices[0]].position[j] - agents[i].position[j]
                    agents[i].position[j] += r.generate_uniform_random_number(0, 1) * diff

                self.counter[i] += 1
            else:
                self.life[i] -= 1

    def update(self, space: Space, function: Function) -> None:
        """Wraps Germinal Center Optimization over all agents and variables.

        Args:
            space: Space containing agents and update-related information.
            function: A Function object that will be used as the objective function.

        """
        # Apply dark zone or light zone based on CR
        if r.generate_uniform_random_number() < self.CR:
            self._dark_zone(space.agents, function)
        else:
            self._light_zone(space.agents)
