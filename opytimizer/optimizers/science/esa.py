"""Electro-Search Algorithm.
"""

import copy
from typing import Any, Dict, Optional

import numpy as np

import opytimizer.math.random as r
import opytimizer.utils.exception as e
from opytimizer.core import Optimizer
from opytimizer.core.function import Function
from opytimizer.core.space import Space
from opytimizer.utils import logging

logger = logging.get_logger(__name__)


class ESA(Optimizer):
    """An ESA class, inherited from Optimizer.

    This is the designed class to define ES-related
    variables and methods.

    References:
        A. Tabari and A. Ahmad. A new optimization method: Electro-Search algorithm.
        Computers & Chemical Engineering (2017).

    """

    def __init__(self, params: Optional[Dict[str, Any]]=None) ->None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.

        """
        # Call parent initializer
        super().__init__()

        # Number of electrons per atom
        self.n_electrons = params.get('n_electrons', 2) if params else 2

        # Initialize orbital radius as None (will be set in compile)
        self.D = None

    @property
    def n_electrons(self) ->int:
        """Number of electrons per atom."""
        return self._n_electrons

    @n_electrons.setter
    def n_electrons(self, n_electrons: int) ->None:
        """Set the number of electrons per atom."""
        # Validate that n_electrons is a positive integer
        if n_electrons < 0:
            raise e.ValueError("'n_electrons' must be >= 0")
        
        self._n_electrons = n_electrons

    @property
    def D(self) ->np.ndarray:
        """Orbital radius."""
        return self._D

    @D.setter
    def D(self, D: np.ndarray) ->None:
        """Set the orbital radius."""
        self._D = D

    def compile(self, space: Space) ->None:
        """Compiles additional information that is used by this optimizer.

        Args:
            space: A Space object containing meta-information.

        """
        # Initialize the orbital radius array based on the number of dimensions
        # D represents the orbital radius for each agent (atom)
        self.D = np.zeros(space.n_agents)

    def update(self, space: Space, function: Function) ->None:
        """Wraps EElectro-Search Algorithm over all agents and variables.

        Args:
            space: Space containing agents and update-related information.
            function: A Function object that will be used as the objective function.

        """
        # Get the best agent (atom with best fitness)
        best_agent = space.best_agent

        # Update each agent (atom)
        for i, agent in enumerate(space.agents):
            # Update the orbital radius for this atom
            # The orbital radius decreases over time (iterations)
            self.D[i] = 1.0 / (i + 1)

            # For each electron in this atom
            for j in range(self.n_electrons):
                # Generate a random position for the electron
                # The electron moves around the atom based on the orbital radius
                r1 = r.generate_uniform_random_number(0, 1)
                r2 = r.generate_uniform_random_number(0, 1)
                
                # Calculate new position based on current position, best position, and orbital radius
                new_position = agent.position + r1 * self.D[i] * (best_agent.position - agent.position) + \
                              r2 * self.D[i] * (np.mean([a.position for a in space.agents], axis=0) - agent.position)

                # Clip the new position to the bounds
                new_position = np.clip(new_position, space.lb, space.ub)

                # Evaluate the new position
                new_fitness = function(new_position)

                # If the new position is better, update the agent
                if new_fitness < agent.fit:
                    agent.position = new_position
                    agent.fit = new_fitness

            # Additional update: move towards the best agent with some randomness
            r3 = r.generate_uniform_random_number(0, 1)
            new_position = agent.position + r3 * self.D[i] * (best_agent.position - agent.position)
            new_position = np.clip(new_position, space.lb, space.ub)
            
            new_fitness = function(new_position)
            if new_fitness < agent.fit:
                agent.position = new_position
                agent.fit = new_fitness
