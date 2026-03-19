"""Pareto-based search space.
"""

import copy
from typing import List, Optional

import numpy as np

from opytimizer.core import Space
from opytimizer.utils import logging

logger = logging.get_logger(__name__)


class ParetoSpace(Space):
    """A ParetoSpace class for agents, variables and methods
    related to the pareto-frontier search space.

    """

    def __init__(self, data_points: np.ndarray, mapping: Optional[List[str]]=None
        ) ->None:
        """Initialization method.

        Args:
            data_points: Pre-defined data points.
            mapping: String-based identifiers for mapping variables' names.

        """
        super().__init__()
        self.mapping = mapping
        self.build(data_points)

    def _load_agents(self, data_points: np.ndarray) -> None:
        """Loads agents from pre-defined data points.

        Args:
            data_points: Pre-defined data points.

        """

        for agent, data in zip(self.agents, data_points):
            agent.position = np.expand_dims(data, -1)

        self.best_agent = copy.deepcopy(self.agents[0])

    def build(self, data_points: np.ndarray) -> None:
        """Builds the object by creating and pre-loading the agents.

        Args:
            data_points: Pre-defined data points.

        """

        self._create_agents()
        self._load_agents(data_points)

        self.built = True

        logger.debug(
            "Agents: %d | Size: (%d, %d) | Built: %s.",
            self.n_agents,
            self.n_variables,
            self.n_dimensions,
            self.built,
        )

    def clip_by_bound(self) -> None:
        """Overrides default function as no clipping should be performed."""

        pass
