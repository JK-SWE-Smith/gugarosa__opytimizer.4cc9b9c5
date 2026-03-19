"""Evolution Strategies.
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


class ES(Optimizer):
    """An ES class, inherited from Optimizer.

    This is the designed class to define ES-related
    variables and methods.

    References:
        T. Bäck and H.–P. Schwefel. An Overview of Evolutionary Algorithms for Parameter Optimization.
        Evolutionary Computation (1993).

    """

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.

        """

        super(ES, self).__init__()

        self.child_ratio = 0.5

        self.build(params)

        logger.info("Class overrided.")

    @property
    def child_ratio(self) -> float:
        """Ratio of children in the population."""

        return self._child_ratio

    @child_ratio.setter
    def child_ratio(self, child_ratio: float) -> None:
        if not isinstance(child_ratio, (float, int)):
            raise e.TypeError("`child_ratio` should be a float or integer")
        if child_ratio < 0 or child_ratio > 1:
            raise e.ValueError("`child_ratio` should be between 0 and 1")

        self._child_ratio = child_ratio

    @property
    def n_children(self) -> int:
        """Number of children."""

        return self._n_children

    @n_children.setter
    def n_children(self, n_children: int) -> None:
        if not isinstance(n_children, int):
            raise e.TypeError("`n_children` should be an integer")
        if n_children < 0:
            raise e.ValueError("`n_children` should be >= 0")

        self._n_children = n_children

    @property
    def strategy(self) -> np.ndarray:
        """Array of strategies."""

        return self._strategy

    @strategy.setter
    def strategy(self, strategy: np.ndarray) -> None:
        if not isinstance(strategy, np.ndarray):
            raise e.TypeError("`strategy` should be a numpy array")

        self._strategy = strategy

    def update(self, space: Space, function: Function) -> None:
        """Wraps Evolution Strategies over all agents and variables.

        Args:
            space: Space containing agents and update-related information.
            function: A Function object that will be used as the objective function.

        """

        n_agents = len(space.agents)

        children = []
        for i in range(self.n_children):
            a = self._mutate_parent(space.agents[i], i, function)
            self._update_strategy(i)

            children.append(a)

        space.agents += children
        space.agents.sort(key=lambda x: x.fit)
        space.agents = space.agents[:n_agents]
