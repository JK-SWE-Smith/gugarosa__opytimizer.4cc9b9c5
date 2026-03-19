"""Walrus Optimization Algorithm.
"""

import copy
import time
from typing import Any, Dict, Optional

import numpy as np

import opytimizer.math.random as r
import opytimizer.utils.logging as l
from opytimizer.core.function import Function
from opytimizer.core.optimizer import Optimizer
from opytimizer.core.space import Space

logger = l.get_logger(__name__)


class WAOA(Optimizer):
    """A WAOA class, inherited from Optimizer.

    This is the designed class to define WAOA-related
    variables and methods.

    References:
        P. Trojovský and M. Dehghani. A new bio-inspired metaheuristic algorithm for
        solving optimization problems based on walruses behavior. Scientific Reports (2023).

    """

    def __init__(self, params: Optional[Dict[str, Any]]=None) -> None:
        """Initialization method.

        Args:
            params (str): Contains key-value parameters to the meta-heuristics.
        """
        super().__init__()
        
        # Number of agents (walruses)
        self.n_agents = params.get('n_agents', 20) if params else 20

    def evaluate(self, space: Space) -> None:
        """Evaluates the search space according to the objective function.

        Args:
            space: A Space object that will be evaluated.

        """
        # Iterate over all agents
        for agent in space.agents:
            # Compute agent's fitness using the objective function
            agent.fit = space.function(agent.position)
            
            # Check if current agent is better than the best agent
            if agent.fit < space.best_agent.fit:
                # Update best agent position and fitness
                space.best_agent.position = copy.deepcopy(agent.position)
                space.best_agent.fit = copy.deepcopy(agent.fit)

    def update(self, space: Space, function: Function, iteration: int) -> None:
        """Wraps Walrus Optimization Algorithm over all agents and variables.

        Args:
            space: Space containing agents and update-related information.
            function: A Function object that will be used as the objective function.
            iteration: Current iteration.

        """
        # Get the number of agents and dimensions
        n_agents = len(space.agents)
        n_variables = space.n_variables
        n_dimensions = space.n_dimensions
        
        # Get the search space bounds
        lower_bound = space.lower_bound
        upper_bound = space.upper_bound
        
        # Get the best agent's position
        best_position = space.best_agent.position
        
        # Calculate the total number of iterations
        n_iterations = space.n_iterations
        
        # Update each agent (walrus)
        for i in range(n_agents):
            # Get current agent
            agent = space.agents[i]
            
            # Generate random value to decide between exploration and exploitation
            r1 = r.generate_uniform_random_number(0, 1)
            
            # Calculate probability threshold that decreases over iterations
            # This balances exploration (early) vs exploitation (late)
            prob = 0.5 * (1 - (iteration / n_iterations))
            
            if r1 < prob:
                # EXPLOITATION PHASE: Move towards best agent
                # Generate random numbers for the update
                r2 = r.generate_uniform_random_number(0, 1)
                r3 = r.generate_uniform_random_number(0, 1)
                
                # Walrus moves towards the best position with some randomization
                for j in range(n_variables):
                    for k in range(n_dimensions):
                        # Update position based on best agent and random movement
                        delta = r2 * (best_position[j][k] - agent.position[j][k])
                        new_position = agent.position[j][k] + r3 * delta
                        
                        # Clip to bounds
                        new_position = np.clip(new_position, lower_bound[j], upper_bound[j])
                        agent.position[j][k] = new_position
            else:
                # EXPLORATION PHASE: Random movement (escaping from attackers)
                # Generate random numbers for exploration
                r4 = r.generate_uniform_random_number(0, 1)
                r5 = r.generate_uniform_random_number(0, 1)
                
                for j in range(n_variables):
                    for k in range(n_dimensions):
                        # Random walk in the search space
                        new_position = agent.position[j][k] + r4 * (upper_bound[j] - lower_bound[j]) * (r5 - 0.5)
                        
                        # Clip to bounds
                        new_position = np.clip(new_position, lower_bound[j], upper_bound[j])
                        agent.position[j][k] = new_position