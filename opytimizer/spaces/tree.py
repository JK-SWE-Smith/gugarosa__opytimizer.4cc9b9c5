"""Tree-based search space.
"""

import copy
from typing import List, Optional, Tuple, Union

import numpy as np

import opytimizer.math.random as r
import opytimizer.utils.constant as c
import opytimizer.utils.exception as e
from opytimizer.core import Agent, Node, Space
from opytimizer.utils import logging

logger = logging.get_logger(__name__)


class TreeSpace(Space):
    """A TreeSpace class for trees, agents, variables and methods
    related to a tree-based search space.

    """

    def __init__(self, n_agents: int, n_variables: int, lower_bound: Union[
        float, List, Tuple, np.ndarray], upper_bound: Union[float, List,
        Tuple, np.ndarray], n_terminals: int=1, min_depth: int=1, max_depth:
        int=3, functions: Optional[List[str]]=None, mapping: Optional[List[
        str]]=None) ->None:
        """Initialization method.

        Args:
            n_agents: Number of agents (trees).
            n_variables: Number of decision variables.
            lower_bound: Minimum possible values.
            upper_bound: Maximum possible values.
            n_terminals: Number of terminal nodes.
            min_depth: Minimum depth of the trees.
            max_depth: Maximum depth of the trees.
            functions: Function nodes.
            mapping: String-based identifiers for mapping variables' names.

        """
        # Call the parent class initializer
        super().__init__(n_agents, n_variables, lower_bound, upper_bound)
        
        # Set tree-specific attributes
        self.n_terminals = n_terminals
        self.min_depth = min_depth
        self.max_depth = max_depth
        
        # Set functions - default to basic arithmetic operations if not provided
        if functions is None:
            self.functions = ['+', '-', '*', '/']
        else:
            self.functions = functions
        
        # Create terminals based on mapping or generate default names
        self._mapping = mapping
        self._create_terminals()
        
        # Initialize trees and best_tree
        self._trees = []
        self._best_tree = None
        
        # Create trees for all agents
        self._create_trees()
        
        # Initialize agents
        self._initialize_agents()

    @property
    def n_terminals(self) -> int:
        """Number of terminal nodes."""
        return self._n_terminals

    @n_terminals.setter
    def n_terminals(self, n_terminals: int) -> None:
        """TODO: Implement this function"""
        if n_terminals < 1:
            raise e.ValueError("'n_terminals' must be >= 1")
        self._n_terminals = n_terminals

    @property
    def min_depth(self) -> int:
        """Minimum depth of the trees."""
        return self._min_depth

    @min_depth.setter
    def min_depth(self, min_depth: int) -> None:
        """TODO: Implement this function"""
        if min_depth < 1:
            raise e.ValueError("'min_depth' must be >= 1")
        self._min_depth = min_depth

    @property
    def max_depth(self) -> int:
        """Maximum depth of the trees."""
        return self._max_depth

    @max_depth.setter
    def max_depth(self, max_depth: int) -> None:
        """TODO: Implement this function"""
        if max_depth < self.min_depth:
            raise e.ValueError("'max_depth' must be >= 'min_depth'")
        self._max_depth = max_depth

    @property
    def functions(self) -> List[str]:
        """Function nodes."""
        return self._functions

    @functions.setter
    def functions(self, functions: List[str]) -> None:
        """TODO: Implement this function"""
        if not functions:
            raise e.ValueError("'functions' cannot be empty")
        self._functions = functions

    @property
    def terminals(self) -> List[str]:
        """Terminals nodes."""
        return self._terminals

    @terminals.setter
    def terminals(self, terminals: List[str]) -> None:
        """TODO: Implement this function"""
        if not terminals:
            raise e.ValueError("'terminals' cannot be empty")
        self._terminals = terminals

    @property
    def trees(self) -> List[Node]:
        """Trees (derived from the Node class)."""
        return self._trees

    @trees.setter
    def trees(self, trees: List[Node]) -> None:
        """TODO: Implement this function"""
        self._trees = trees

    @property
    def best_tree(self) -> Node:
        """Best tree."""
        return self._best_tree

    @best_tree.setter
    def best_tree(self, best_tree: Node) -> None:
        """TODO: Implement this function"""
        self._best_tree = best_tree

    def _create_terminals(self) -> None:
        """Creates a list of terminals."""
        if self._mapping is not None:
            # Use provided mapping as terminal names
            self._terminals = self._mapping.copy()
        else:
            # Generate default terminal names based on n_variables
            self._terminals = [f'x{i}' for i in range(self.n_variables)]
        
        # Add ephemeral random constants if n_terminals > n_variables
        if self.n_terminals > self.n_variables:
            # Add some constant terminals
            for i in range(self.n_terminals - self.n_variables):
                self._terminals.append(f'c{i}')

    def _create_trees(self) -> None:
        """Creates a list of trees based on the GROW algorithm."""
        self._trees = []
        for _ in range(self.n_agents):
            tree = self.grow(self.min_depth, self.max_depth)
            self._trees.append(tree)

    def _initialize_agents(self) -> None:
        """Initializes agents with their positions and defines a best agent."""
        # Initialize agents with empty positions (trees are stored separately)
        self.agents = [Agent(n_variables=self.n_variables) for _ in range(self.n_agents)]
        
        # Assign trees to agents
        for i, agent in enumerate(self.agents):
            agent.position = self._trees[i]
        
        # Define the best agent based on the first agent (will be updated during optimization)
        self.best_agent = copy.deepcopy(self.agents[0])
        self.best_agent.position = copy.deepcopy(self._trees[0])

    def grow(self, min_depth: int = 1, max_depth: int = 3) -> Node:
        """Creates a random tree based on the GROW algorithm.

        References:
            S. Luke. Two Fast Tree-Creation Algorithms for Genetic Programming.
            IEEE Transactions on Evolutionary Computation (2000).

        Args:
            min_depth: Minimum depth of the tree.
            max_depth: Maximum depth of the tree.

        Returns:
            (Node): Random tree based on the GROW algorithm.

        """
        # Start from root at depth 0
        return self._grow_recursive(0, min_depth, max_depth)

    def _grow_recursive(self, current_depth: int, min_depth: int, max_depth: int) -> Node:
        """Helper method for recursive tree building.
        
        Args:
            current_depth: Current depth in the tree.
            min_depth: Minimum depth of the tree.
            max_depth: Maximum depth of the tree.
            
        Returns:
            (Node): A node in the tree.
        """
        # If we've reached max depth, we must create a terminal
        if current_depth >= max_depth:
            # Select a random terminal
            terminal = r.generate_integer_random_number(0, len(self.terminals))
            return Node(name=self.terminals[terminal], type_=False)
        
        # If we're at or past min_depth, we can choose between function and terminal
        if current_depth >= min_depth:
            # Randomly decide whether to create a function or terminal node
            # 50% chance for each
            if r.generate_uniform_random_number() < 0.5:
                # Create a function node
                func_idx = r.generate_integer_random_number(0, len(self.functions))
                node = Node(name=self.functions[func_idx], type_=True)
                
                # Function nodes need children (typically 2 for binary operations)
                # For simplicity, we'll use 2 children
                node.children = [
                    self._grow_recursive(current_depth + 1, min_depth, max_depth),
                    self._grow_recursive(current_depth + 1, min_depth, max_depth)
                ]
                return node
        
        # Default: create a function node (or continue building if not at min_depth yet)
        func_idx = r.generate_integer_random_number(0, len(self.functions))
        node = Node(name=self.functions[func_idx], type_=True)
        
        # Function nodes need children
        node.children = [
            self._grow_recursive(current_depth + 1, min_depth, max_depth),
            self._grow_recursive(current_depth + 1, min_depth, max_depth)
        ]
        return node
