"""Queuing Search Algorithm.
"""

import copy
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import opytimizer.math.random as r
import opytimizer.utils.constant as c
from opytimizer.core import Optimizer
from opytimizer.core.agent import Agent
from opytimizer.core.function import Function
from opytimizer.core.space import Space
from opytimizer.utils import logging

logger = logging.get_logger(__name__)


class QSA(Optimizer):
    """A QSA class, inherited from Optimizer.

    This is the designed class to define QSA-related
    variables and methods.

    References:
        J. Zhang et al. Queuing search algorithm: A novel metaheuristic algorithm
        for solving engineering optimization problems.
        Applied Mathematical Modelling (2018).

    """

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.

        """

        logger.info("Overriding class: Optimizer -> QSA.")

        super(QSA, self).__init__()

        self.build(params)

        logger.info("Class overrided.")

    def _business_one(
        self, agents: List[Agent], function: Function, beta: float
    ) -> None:
        """Performs the first business phase.

        Args:
            agents: List of agents.
            function: A Function object that will be used as the objective function.
            beta: Range of fluctuation.

        """

        agents.sort(key=lambda x: x.fit)

        A_1, A_2, A_3 = (
            copy.deepcopy(agents[0]),
            copy.deepcopy(agents[1]),
            copy.deepcopy(agents[2]),
        )

        q_1, q_2, _ = self._calculate_queue(len(agents), A_1.fit, A_2.fit, A_3.fit)

        # Represents the update patterns by eq. 4 and eq. 5
        case = None

        for i, agent in enumerate(agents):
            a = copy.deepcopy(agent)

            if i < q_1:
                if i == 0:
                    case = 1

                A = copy.deepcopy(A_1)
            elif q_1 <= i < q_1 + q_2:
                if i == q_1:
                    case = 1

                A = copy.deepcopy(A_2)
            else:
                if i == q_1 + q_2:
                    case = 1

                A = copy.deepcopy(A_3)

            alpha = r.generate_uniform_random_number(-1, 1)
            E = r.generate_gamma_random_number(
                1, 0.5, (agent.n_variables, agent.n_dimensions)
            )

            if case == 1:
                e = r.generate_gamma_random_number(1, 0.5, 1)

                # Calculates the fluctuation (eq. 6)
                F_1 = beta * alpha * (E * np.fabs(A.position - a.position)) + e * (
                    A.position - a.position
                )

                # Updates the temporary agent's position (eq. 4)
                a.position = A.position + F_1

                a.fit = function(a.position)
                if a.fit < agent.fit:
                    agent.position = copy.deepcopy(a.position)
                    agent.fit = copy.deepcopy(a.fit)

                    case = 1
                else:
                    case = 2
            else:
                # Calculates the fluctuation (eq. 7)
                F_2 = beta * alpha * (E * np.fabs(A.position - a.position))

                # Updates the temporary agent's position (eq. 5)
                a.position += F_2

                a.fit = function(a.position)
                if a.fit < agent.fit:
                    agent.position = copy.deepcopy(a.position)
                    agent.fit = copy.deepcopy(a.fit)

                    case = 2
                else:
                    case = 1

    def _business_three(self, agents: List[Agent], function: Function) -> None:
        """Performs the third business phase.

        Args:
            agents: List of agents.
            function: A Function object that will be used as the objective function.

        """

        agents.sort(key=lambda x: x.fit)

        pr = [i / len(agents) for i in range(1, len(agents) + 1)]

        for i, agent in enumerate(agents):
            a = copy.deepcopy(agent)

            for j in range(agent.n_variables):
                r1 = r.generate_uniform_random_number()
                if r1 < pr[i]:
                    A_1, A_2 = np.random.choice(agents, 2, replace=False)
                    e = r.generate_gamma_random_number(1, 0.5, 1)

                    # Updates temporary agent's position (eq. 17)
                    a.position[j] = A_1.position[j] + e * (
                        A_2.position[j] - a.position[j]
                    )

                a.fit = function(a.position)
                if a.fit < agent.fit:
                    agent.position = copy.deepcopy(a.position)
                    agent.fit = copy.deepcopy(a.fit)
