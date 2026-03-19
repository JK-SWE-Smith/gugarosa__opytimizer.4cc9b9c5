"""Grid-based search space.
"""

import copy
from typing import List, Optional, Tuple, Union

import numpy as np

import opytimizer.utils.exception as e
from opytimizer.core import Space
from opytimizer.utils import logging

logger = logging.get_logger(__name__)


class GridSpace(Space):
    """A GridSpace class for agents, variables and methods
    related to the grid search space.

    """

    def __init__(
        self,
        n_variables: int,
        step: Union[float, List, Tuple, np.ndarray],
        lower_bound: Union[float, List, Tuple, np.ndarray],
        upper_bound: Union[float, List, Tuple, np.ndarray],
        mapping: Optional[List[str]] = None,
    ) -> None:
        """Initialization method.

        Args:
            n_variables: Number of decision variables.
            step: Variables' steps.
            lower_bound: Minimum possible values.
            upper_bound: Maximum possible values.
            mapping: String-based identifiers for mapping variables' names.

        """

        logger.info("Overriding class: Space -> GridSpace.")

        n_agents = 1
        n_dimensions = 1

        super(GridSpace, self).__init__(
            n_agents, n_variables, n_dimensions, lower_bound, upper_bound, mapping
        )

        self.step = np.asarray(step)

        self._create_grid()
        self.build()

        logger.info("Class overrided.")

    @property
    def step(self) -> np.ndarray:
        """Step size of each variable."""

        return -self._step

    @step.setter
    def step(self, step: np.ndarray) -> None:
        if not isinstance(step, np.ndarray):
            raise e.TypeError("`step` should be a numpy array")
        if not step.shape:
            step = np.expand_dims(step, -1)
        if step.shape[0] != self.n_variables:
            raise e.SizeError("`step` should be the same size as `n_variables`")

        self._step = step

    @property
    def grid(self) -> np.ndarray:
        """Grid with possible search values."""

        return self._grid

    @grid.setter
    def grid(self, grid: np.ndarray) -> None:
        if not isinstance(grid, np.ndarray):
            raise e.TypeError("`grid` should be a numpy array")

        self._grid = grid

    def _create_grid(self) -> None:
        """Creates a grid of possible search values."""
        # For each variable, create a range of values from lower_bound to upper_bound with step
        grids = []
        for i in range(self.n_variables):
            values = np.arange(
                self.lower_bound[i], 
                self.upper_bound[i] + self.step[i], 
                self.step[i]
            )
            # Ensure we don't exceed the upper bound
            values = values[values <= self.upper_bound[i]]
            grids.append(values)
    
        # Create cartesian product of all variable ranges
        mesh = np.meshgrid(*grids)
    
        # Reshape to have each row as a single combination
        self._grid = np.array(mesh).reshape(self.n_variables, -1).T

    def _initialize_agents(self) -> None:
        """Initializes agents with their positions and defines a best agent."""

        for agent, grid in zip(self.agents, self.grid):
            agent.fill_with_static(grid)

        self.best_agent = copy.deepcopy(self.agents[0])
