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

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.

        """

        logger.info("Overriding class: Optimizer -> COA.")

        super(COA, self).__init__()

        self.n_p = 2

        self.build(params)

        logger.info("Class overrided.")

    @property
    def n_p(self) -> int:
        """Number of packs."""

        return self._n_p

    @n_p.setter
    def n_p(self, n_p: int) -> None:
        if not isinstance(n_p, int):
            raise e.TypeError("`n_p` should be an integer")
        if n_p <= 0:
            raise e.ValueError("`n_p` should be > 0")

        self._n_p = n_p

    @property
    def n_c(self) -> int:
        """Number of coyotes per pack."""

        return self._n_c

    @n_c.setter
    def n_c(self, n_c: int) -> None:
        if not isinstance(n_c, int):
            raise e.TypeError("`n_c` should be an integer")
        if n_c <= 0:
            raise e.ValueError("`n_c` should be > 0")

        self._n_c = n_c

    def compile(self, space: Space) -> None:
        """Compiles additional information that is used by this optimizer.

        Args:
            space: A Space object containing meta-information.

        """

        self.n_c = space.n_agents // self.n_p

    def _get_agents_from_pack(self, agents: List[Agent], index: int) -> List[Agent]:
        """Gets a set of agents from a specified pack.

        Args:
            agents: List of agents.
            index: Index of pack.

        Returns:
            (List[Agent]): A sorted list of agents that belongs to the specified pack.

        """

        start, end = index * self.n_c, (index + 1) * self.n_c

        if (index + 1) == self.n_p:
            return sorted(agents[start:], key=lambda x: x.fit)

        return sorted(agents[start:end], key=lambda x: x.fit)
