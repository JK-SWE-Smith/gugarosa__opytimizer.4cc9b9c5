"""Darcy Optimization Algorithm.
"""

from typing import Any, Dict, Optional

import numpy as np

import opytimizer.math.random as rnd
import opytimizer.utils.exception as e
from opytimizer.core import Optimizer
from opytimizer.core.space import Space
from opytimizer.utils import logging

logger = logging.get_logger(__name__)


class DOA(Optimizer):
    """A DOA class, inherited from Optimizer.

    This is the designed class to define DOA-related
    variables and methods.

    References:
        F. Demir et al. A survival classification method for hepatocellular carcinoma patients
        with chaotic Darcy optimization method based feature selection.
        Medical Hypotheses (2020).

    """

    def __init__(self, params: Optional[Dict[str, Any]]=None) ->None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.

        """
        super().__init__(params)

        self.r = 4.0
        self.chaotic_map = None

        if params is not None:
            self.r = params.get('r', self.r)

    @property
    def r(self) ->float:
        """Chaos multiplier."""
        return self._r

    @r.setter
    def r(self, r: float) ->None:
        """TODO: Implement this function"""
        self._r = r

    @property
    def chaotic_map(self) ->np.ndarray:
        """Array of chaotic maps."""
        return self._chaotic_map

    @chaotic_map.setter
    def chaotic_map(self, chaotic_map: np.ndarray) ->None:
        """TODO: Implement this function"""
        self._chaotic_map = chaotic_map

    def compile(self, space: Space) ->None:
        """Compiles additional information that is used by this optimizer.

        Args:
            space: A Space object containing meta-information.

        """
        n_agents = space.n_agents
        n_variables = space.n_variables
        n_dimensions = space.n_dimensions

        self.chaotic_map = rnd.generate_uniform_random_matrix(
            n_agents, n_variables * n_dimensions
        )

    def _calculate_chaotic_map(self, lb: float, ub: float) ->float:
        """Calculates the chaotic map (eq. 3).

        Args:
            lb: Lower bound value.
            ub: Upper bound value.

        Returns:
            (float): A new value for the chaotic map.

        """
        return self.r * self.chaotic_map * (1 - self.chaotic_map) * (ub - lb) + lb

    def update(self, space: Space) ->None:
        """Wraps Darcy Optimization Algorithm over all agents and variables.

        Args:
            space: Space containing agents and update-related information.

        """
        for i in range(space.n_agents):
            for j in range(space.n_variables):
                for k in range(space.n_dimensions):
                    best = space.best_agent.position[j][k]

                    r1 = rnd.generate_uniform_random_number()
                    r2 = rnd.generate_uniform_random_number()

                    self.chaotic_map = self.r * space.agents[i].position[j][k] * (
                        1 - space.agents[i].position[j][k]
                    )

                    if r1 < 0.5:
                        space.agents[i].position[j][k] += r2 * (
                            best - self._calculate_chaotic_map(
                                space.agents[i].position[j][k], best
                            )
                        )
                    else:
                        space.agents[i].position[j][k] -= r2 * (
                            best - self._calculate_chaotic_map(
                                space.agents[i].position[j][k], best
                            )
                        )

            space.agents[i].clip_by_bound()
