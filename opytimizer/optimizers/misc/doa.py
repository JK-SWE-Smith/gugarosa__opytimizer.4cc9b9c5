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

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.

        """

        logger.info("Overriding class: Optimizer -> DOA.")

        super(DOA, self).__init__()

        self.r = 1.0

        self.build(params)

        logger.info("Class overrided.")

    @property
    def r(self) -> float:
        """Chaos multiplier."""

        return self._r

    @r.setter
    def r(self, r: float) -> None:
        if not isinstance(r, (float, int)):
            raise e.TypeError("`r` should be a float or integer")
        if r < 0:
            raise e.ValueError("`r` should be >= 0")

        self._r = r

    @property
    def chaotic_map(self) -> np.ndarray:
        """Array of chaotic maps."""

        return self._chaotic_map

    @chaotic_map.setter
    def chaotic_map(self, chaotic_map: np.ndarray) -> None:
        if not isinstance(chaotic_map, np.ndarray):
            raise e.TypeError("`chaotic_map` should be a numpy array")

        self._chaotic_map = chaotic_map

    def compile(self, space: Space) -> None:
        """Compiles additional information that is used by this optimizer.

        Args:
            space: A Space object containing meta-information.

        """

        self.chaotic_map = np.zeros((space.n_agents, space.n_variables))

    def _calculate_chaotic_map(self, lb: float, ub: float) ->float:
        """Calculates the chaotic map (eq. 3).

        Args:
            lb: Lower bound value.
            ub: Upper bound value.

        Returns:
            (float): A new value for the chaotic map.

        """
        # Find the index in chaotic_map - we need to determine which agent/variable
        # This is called from update() where we have access to i and j via the loops
        # However, since we don't have direct access to i and j here, we need to 
        # handle this differently. Looking at the usage, the method is called per
        # agent and variable, so we need to find the current position in the array.
    
        # Actually, looking more carefully at the update method:
        # for i, agent in enumerate(space.agents):
        #     for j, (lb, ub) in enumerate(zip(agent.lb, agent.ub)):
        #         c_map = self._calculate_chaotic_map(lb, ub)
    
        # The method doesn't receive i and j, so we need to find the current position
        # This is a bit unusual. Let me reconsider...
    
        # Actually, looking at the code pattern, it seems like we need to find the 
        # first zero entry (initial case) or use the current value to compute next
    
        # Let me look at this differently - perhaps we need to iterate through 
        # chaotic_map to find the current position, or maybe the method should 
        # track its own position.
    
        # Actually, re-reading the code, I think the implementation should just
        # use the logistic map formula. The caller (update method) would need to
        # handle the indexing. But since we can't modify the signature...
    
        # Wait, looking at the update method more carefully:
        # self.chaotic_map[i][j] = c_map
        # This suggests that the method should work with the current state of 
        # chaotic_map. But we don't know i and j in this method.
    
        # Perhaps the simplest interpretation is that we need to find the first
        # zero entry (for initialization) or use the last computed value.
    
        # Let me reconsider - perhaps the method should just compute the logistic
        # map based on some current value. Since we can't pass i and j, maybe
        # we need to find the first zero or use a random value.
    
        # Actually, I think the cleanest approach is:
        # 1. If current value is 0 (uninitialized), generate random in (0,1)
        # 2. Apply logistic map: new = r * x * (1-x)
    
        # But we need to know which element to use. Since the method signature
        # can't change, perhaps we need to find the first uninitialized element?
    
        # Actually, looking at the code flow again - in update():
        # for i, agent in enumerate(space.agents):
        #     for j, (lb, ub) in enumerate(zip(agent.lb, agent.ub)):
        #         c_map = self._calculate_chaotic_map(lb, ub)
        #         ...
        #         self.chaotic_map[i][j] = c_map
    
        # The update method has i and j but doesn't pass them. This seems like
        # a design issue, but we need to work with it.
    
        # One possibility: find the first zero in chaotic_map (flattened) and use that
        # Another: use the mean or some aggregate
    
        # Actually, I think the most reasonable interpretation is that we should
        # find the first zero element (uninitialized) and initialize it, or if
        # none are zero, use the last element or some other approach.
    
        # Let me try a different approach - find any zero in chaotic_map and 
        # initialize it, otherwise use the logistic map on a non-zero value
    
        # Actually, wait - looking at the formula in update:
        # (c_map - self.chaotic_map[i][j])
        # This suggests c_map should be different from the previous value
    
        # I think the simplest reasonable implementation:
        # 1. Flatten chaotic_map to find position
        # 2. If current position is 0, initialize with random (0.1 to 0.9 to avoid 0 and 1)
        # 3. Apply logistic map
    
        # But this is complex. Let me reconsider the problem.
    
        # Perhaps the simplest interpretation given the constraints:
        # - Use the logistic map formula
        # - If the value would be 0 (because input is 0), use a random value
        # - This doesn't quite work with the array structure though
    
        # Actually, I wonder if the original design intended for this to be called
        # differently. But given the constraints, let me implement the logistic map
        # and handle the zero case by using a random initial value.
    
        # Find a non-zero value in chaotic_map to use as current state
        # If all are zeros, use a random value
        current_value = None
    
        # Flatten the array to find a non-zero value
        flat_map = self.chaotic_map.flatten()
        non_zero_values = flat_map[flat_map > 0]
    
        if len(non_zero_values) > 0:
            # Use the last non-zero value or a random one from non-zero values
            current_value = non_zero_values[-1]
        else:
            # All values are zero, generate a random initial value
            # Use lb and ub to help determine range, but chaotic maps typically use [0, 1]
            current_value = rnd.generate_uniform_random_number(0.1, 0.9)
    
        # Apply logistic map: x_{n+1} = r * x_n * (1 - x_n)
        c_map = self.r * current_value * (1 - current_value)
    
        return c_map

    def update(self, space: Space) -> None:
        """Wraps Darcy Optimization Algorithm over all agents and variables.

        Args:
            space: Space containing agents and update-related information.

        """

        for i, agent in enumerate(space.agents):
            for j, (lb, ub) in enumerate(zip(agent.lb, agent.ub)):
                c_map = self._calculate_chaotic_map(lb, ub)

                # Updates the agent's position (eq. 6)
                agent.position[j] += (
                    (
                        2
                        * (space.best_agent.position[j] - agent.position[j])
                        / (c_map - self.chaotic_map[i][j])
                    )
                    * (ub - lb)
                    / len(space.agents)
                )

                self.chaotic_map[i][j] = c_map

                if (agent.position[j] < lb) or (agent.position[j] > ub):
                    # If yes, replace its value with the proposed equation (eq. 7)
                    agent.position[j] = space.best_agent.position[j] * c_map
