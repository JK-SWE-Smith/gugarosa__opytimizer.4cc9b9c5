"""Sine Cosine Algorithm.
"""

from typing import Any, Dict, Optional

import numpy as np

import opytimizer.math.random as r
import opytimizer.utils.exception as e
from opytimizer.core import Optimizer
from opytimizer.core.space import Space
from opytimizer.utils import logging

logger = logging.get_logger(__name__)


class SCA(Optimizer):
    """A SCA class, inherited from Optimizer.

    This is the designed class to define SCA-related
    variables and methods.

    References:
        S. Mirjalili. SCA: A Sine Cosine Algorithm for solving optimization problems.
        Knowledge-Based Systems (2016).

    """

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.

        """

        logger.info("Overriding class: Optimizer -> SCA.")

        super(SCA, self).__init__()

        self.r_min = 0
        self.r_max = 2

        self.a = 3

        self.build(params)

        logger.info("Class overrided.")

    @property
    def r_min(self) -> float:
        """Minimum function range."""

        return self._r_min

    @r_min.setter
    def r_min(self, r_min: float) -> None:
        if not isinstance(r_min, (float, int)):
            raise e.TypeError("`r_min` should be a float or integer")
        if r_min < 0:
            raise e.ValueError("`r_min` should be >= 0")

        self._r_min = r_min

    @property
    def r_max(self) -> float:
        """Maximum function range."""

        return self._r_max

    @r_max.setter
    def r_max(self, r_max: float) -> None:
        if not isinstance(r_max, (float, int)):
            raise e.TypeError("`r_max` should be a float or integer")
        if r_max < 0:
            raise e.ValueError("`r_max` should be >= 0")
        if r_max < self.r_min:
            raise e.ValueError("`r_max` should be >= `r_min`")

        self._r_max = r_max

    @property
    def a(self) -> float:
        """Loudness parameter."""

        return self._a

    def _update_position(
        self,
        agent_position: np.ndarray,
        best_position: np.ndarray,
        r1: float,
        r2: float,
        r3: float,
        r4: float,
    ) -> np.ndarray:
        """Updates a single particle position over a single variable (eq. 3.3).

        Args:
            agent_position: Agent's current position.
            best_position: Global best position.
            r1: Controls the next position's region.
            r2: Defines how far the movement should be.
            r3: Random weight for emphasizing or deemphasizing the movement.
            r4: Random number to decide whether sine or cosine should be used.

        Returns:
            (np.ndarray): A new position.

        """

        if r4 < 0.5:
            new_position = agent_position + r1 * np.sin(r2) * np.fabs(
                r3 * best_position - agent_position
            )

        else:
            new_position = agent_position + r1 * np.cos(r2) * np.fabs(
                r3 * best_position - agent_position
            )

        return new_position
