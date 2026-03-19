"""Boolean Manta Ray Foraging Optimization.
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


class BMRFO(Optimizer):
    """A BMRFO class, inherited from Optimizer.

    This is the designed class to define boolean MRFO-related
    variables and methods.

    References:
        Publication pending.

    """

    def __init__(self, params: Optional[Dict[str, Any]]=None) ->None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.

        """
        # Call parent class
        super().__init__()
        
        # Set somersault factor (default: 2.0)
        S = params.get('S', 2.0) if params else 2.0
        self.S = np.array([S])

    @property
    def S(self) ->np.ndarray:
        """Somersault foraging."""
        return self._S

    @S.setter
    def S(self, S: np.ndarray) ->None:
        """TODO: Implement this function"""
        self._S = S

    def _cyclone_foraging(self, agents: List[Agent], best_position: np.
        ndarray, i: int, iteration: int, n_iterations: int) ->np.ndarray:
        """Performs the cyclone foraging procedure.

        Args:
            agents: List of agents.
            best_position: Global best position.
            i: Current agent's index.
            iteration: Current iteration.
            n_iterations: Maximum number of iterations.

        Returns:
            (np.ndarray): A new cyclone foraging.

        """
        # Get current agent position
        position = agents[i].position.copy()
        
        # Get problem dimensions
        n_agents = len(agents)
        n_variables = len(position)
        
        # Calculate the cyclone factor (decreases from 2 to 0)
        r_val = iteration / n_iterations
        S_cyclone = 2.0 * (1.0 - r_val)
        
        # Select a random agent different from current
        j = r.generate_integer_random_number(0, n_agents)
        while j == i:
            j = r.generate_integer_random_number(0, n_agents)
        
        # Get random agent position
        random_position = agents[j].position.copy()
        
        # Calculate new position using cyclone foraging
        new_position = np.zeros(n_variables)
        
        for d in range(n_variables):
            # Generate random values
            r1 = r.generate_uniform_random_number()
            r2 = r.generate_uniform_random_number()
            
            # Cyclone foraging equation
            if r2 < 0.5:
                # Move towards random agent
                new_position[d] = random_position[d] + r1 * (S_cyclone * random_position[d] - position[d])
            else:
                # Move towards best position
                new_position[d] = best_position[d] + r1 * (S_cyclone * best_position[d] - position[d])
        
        return new_position

    def _chain_foraging(self, agents: List[Agent], best_position: np.
        ndarray, i: int) ->np.ndarray:
        """Performs the chain foraging procedure.

        Args:
            agents: List of agents.
            best_position: Global best position.
            i: Current agent's index.

        Returns:
            (np.ndarray): A new chain foraging.

        """
        # Get current agent position
        position = agents[i].position.copy()
        
        # Get problem dimensions
        n_variables = len(position)
        
        # Determine the leader (previous agent or best)
        if i == 0:
            # First agent follows the best
            leader_position = best_position
        else:
            # Other agents follow the previous agent
            leader_position = agents[i-1].position
        
        # Calculate new position using chain foraging
        new_position = np.zeros(n_variables)
        
        for d in range(n_variables):
            # Generate random values
            r1 = r.generate_uniform_random_number()
            r2 = r.generate_uniform_random_number()
            
            # Weight factor based on agent index
            w = 1.0 + r1 * (i / len(agents))
            
            # Chain foraging equation
            new_position[d] = leader_position[d] + r2 * (w * leader_position[d] - position[d]) + r1 * (best_position[d] - position[d]) / w
        
        return new_position

    def _somersault_foraging(self, position: np.ndarray, best_position: np.
        ndarray) ->np.ndarray:
        """Performs the somersault foraging procedure.

        Args:
            position: Agent's current position.
            best_position: Global best position.

        Returns:
            (np.ndarray): A new somersault foraging.

        """
        # Get problem dimensions
        n_variables = len(position)
        
        # Calculate new position using somersault foraging
        new_position = np.zeros(n_variables)
        
        for d in range(n_variables):
            # Generate random value
            r1 = r.generate_uniform_random_number()
            
            # Somersault foraging equation
            # Using the S property (somersault factor)
            new_position[d] = position[d] + float(self.S[0]) * (r1 * best_position[d] - position[d])
        
        return new_position

    def update(self, space: Space, function: Function, iteration: int,
        n_iterations: int) ->None:
        """Wraps Boolean Manta Ray Foraging Optimization over all agents and variables.

        Args:
            space: Space containing agents and update-related information.
            function: A Function object that will be used as the objective function.
            iteration: Current iteration.
            n_iterations: Maximum number of iterations.

        """
        # Get agents from space
        agents = space.agents
        
        # Get best agent's position
        best_position = space.best_agent.position
        
        # Iterate through all agents
        for i, agent in enumerate(agents):
            # Randomly choose between chain and cyclone foraging
            r_val = r.generate_uniform_random_number()
            
            if r_val < 0.5:
                # Chain foraging
                new_position = self._chain_foraging(agents, best_position, i)
            else:
                # Cyclone foraging
                new_position = self._cyclone_foraging(agents, best_position, i, iteration, n_iterations)
            
            # Apply somersault foraging
            new_position = self._somersault_foraging(new_position, best_position)
            
            # Clip to search space bounds
            new_position = np.clip(new_position, space.lb, space.ub)
            
            # Update agent position
            agent.position = new_position
            
            # Evaluate fitness
            agent.fit = function(agent.position)
        
        # Update space's best agent
        space.best_agent = min(agents, key=lambda a: a.fit)
