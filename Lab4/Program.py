from dataclasses import dataclass, field
from itertools import product
from typing import List, Tuple, Optional

from anytree import Node, RenderTree
from color_print import *


@dataclass(frozen=True)
class Market:
    @dataclass(frozen=True)
    class Situation:
        name: str
        probability: float
        factors: Tuple[float, ...]

    @dataclass(frozen=True)
    class Stage:
        situations: Tuple['Market.Situation', ...]

    stages: Tuple[Stage, ...]
    package_prices: Tuple[int, ...]
    min_limits: Tuple[int, ...]
    commissions: Tuple[float, ...]

    def __post_init__(self):
        n_holdings = self.n_holdings
        for stage in self.stages:
            for situation in stage.situations:
                if n_holdings != len(situation.factors):
                    raise ValueError("Uneven number of holdings")
        if len(self.package_prices) != n_holdings:
            raise ValueError("The number of package prices is not comparable to the number of holdings")
        if len(self.min_limits) != n_holdings:
            raise ValueError("The number of minimum limits is not comparable to the number of holdings")
        if len(self.commissions) != n_holdings:
            raise ValueError("The number of commissions is not comparable to the number of holdings")

    @property
    def n_stages(self) -> int:
        return len(self.stages)

    @property
    def n_holdings(self) -> int:
        return len(self.stages[0].situations[0].factors)

    def n_situations(self, stage_idx: int) -> int:
        return len(self.stages[stage_idx].situations)


@dataclass(frozen=True)
class State:
    holdings_prices: Tuple[int, ...]
    cash: int

    @property
    def wealth(self) -> int:
        return self.cash + sum(self.holdings_prices)

    def __str__(self) -> str:
        return f"holdings ({', '.join(map(str, self.holdings_prices))}) + cash ({self.cash})"


@dataclass
class StateNode:
    state: State
    expected_wealth: Optional[int] = None

@dataclass
class ManageNode(StateNode):
    children: List['SituationNode'] = field(default_factory=list)
    situations: List[Market.Situation] = field(default_factory=list)

@dataclass
class SituationNode(StateNode):
    best_manage: Optional[ManageNode] = None
    manages: List[ManageNode] = field(default_factory=list)


@dataclass
class StatesTree:
    def __init__(self, initial_state: State, market: Market):
        self.market = market
        self.nodes = self.__build(initial_state)
        self.root = self.nodes[0][initial_state]
        self.__start_wealth = initial_state.wealth
        self.__calculate_expected_wealth()

    def __build(self, initial_state: State) -> List[dict]:
        nodes = [dict() for _ in range(self.market.n_stages * 2 + 1)]
        nodes[0][initial_state] = SituationNode(state=initial_state)
        print_label(f"0/{self.market.n_stages * 2 + 1} layer size 1")
        for i in range(self.market.n_stages):
            for state, node in nodes[i * 2].items():
                for new_state in self.__get_manage_states(state):
                    if new_state not in nodes[i * 2 + 1]:
                        nodes[i * 2 + 1][new_state] = ManageNode(state=new_state)
                    node.manages.append(nodes[i * 2 + 1][new_state])
            print_label(f"{i * 2 + 1}/{self.market.n_stages * 2 + 1} layer size {len(nodes[i * 2 + 1])}")

            stage_situations = self.market.stages[i].situations
            for state, node in nodes[i * 2 + 1].items():
                for situation in stage_situations:
                    new_holdings = tuple(int(h * f) for h, f in zip(state.holdings_prices, situation.factors))
                    if any(new_holdings[j] < self.market.min_limits[j] for j in range(len(new_holdings))):
                        continue
                    new_state = State(holdings_prices=new_holdings, cash=state.cash)
                    if new_state not in nodes[i * 2 + 2]:
                        nodes[i * 2 + 2][new_state] = SituationNode(state=new_state)
                    node.children.append(nodes[i * 2 + 2][new_state])
                    node.situations.append(situation)
            print_label(f"{i * 2 + 2}/{self.market.n_stages * 2 + 1} layer size {len(nodes[i * 2 + 2])}")

        return nodes

    def __calculate_expected_wealth(self):
        for node in self.nodes[self.market.n_stages * 2].values():
            node.expected_wealth = node.state.wealth

        for i in range(self.market.n_stages - 1, -1, -1):
            for node in self.nodes[i * 2 + 1].values():
                node.expected_wealth = 0
                for child, situation in zip(node.children, node.situations):
                    node.expected_wealth += int(child.expected_wealth * situation.probability)

            for node in self.nodes[i * 2].values():
                best_manage: Optional[ManageNode] = None
                for manage in node.manages:
                    if best_manage is None or manage.expected_wealth > best_manage.expected_wealth:
                        best_manage = manage
                node.best_manage = best_manage
                node.expected_wealth = best_manage.expected_wealth if best_manage is not None else 0


    def __get_manage_states(self, state: State) -> List[State]:
        offsets = self.market.package_prices
        min_limits = self.market.min_limits
        commissions = self.market.commissions
        holdings = state.holdings_prices
        cash = state.cash

        min_values = [
            min_limit + (holding - min_limit) % offset
            for holding, offset, min_limit in zip(holdings, offsets, min_limits)
        ]
        sale_benefit = [
            (holding - min_limit) // offset * int(offset * (1 - commission))
            for holding, offset, commission, min_limit in zip(holdings, offsets, commissions, min_limits)
        ]
        all_benefit = sum(sale_benefit) + cash
        purchase_money = [all_benefit - benefit for benefit in sale_benefit]

        max_values = [
            holding + money // int(offset * (1 + commission)) * offset
            for holding, offset, commission, money in zip(holdings, offsets, commissions, purchase_money)
        ]

        holding_price_options = [
            range(mn, mx + 1, offset)
            for mn, mx, offset in zip(min_values, max_values, offsets)
        ]

        result = []
        for combination in product(*holding_price_options):
            differences = [
                (new_holding - holding) // offset
                for new_holding, holding, offset in zip(combination, holdings, offsets)
            ]
            new_cash = cash - sum(
                difference * int(offset * (1 + commission)) if difference >= 0 else
                difference * int(offset * (1 - commission))
                for difference, offset, commission in zip(differences, offsets, commissions)
            )
            if new_cash >= 0:
                result.append(State(holdings_prices=tuple(combination), cash=new_cash))
        return result

    def __build_decision_tree(self, situation_node: SituationNode, parent: Optional[Node] = None, probability: float = 1.0) -> Node:
        color_func = error if situation_node.state.wealth < self.__start_wealth else success
        state = Node(f"State {situation_node.state} = wealth {color_func(situation_node.state.wealth)} prob. {probability * 100:.2f}%", parent=parent)
        if situation_node.best_manage is None:
            return state

        manage = Node(f"Manage {situation_node.best_manage.state} [expected wealth {situation_node.best_manage.expected_wealth}]", parent=state)

        for child, situation in zip(situation_node.best_manage.children, situation_node.best_manage.situations):
            self.__build_decision_tree(child, manage, probability * situation.probability)

        return state

    def __build_options_tree(self, situation_node: SituationNode, parent: Optional[Node] = None, probability: float = 1.0) -> Node:
        state = Node(f"State {situation_node.state} = wealth {situation_node.state.wealth} prob. {probability * 100:.2f}%", parent=parent)
        if len(situation_node.manages) == 0:
            return state

        for manage_node in situation_node.manages:
            manage = Node(f"Manage {manage_node.state} [expected wealth {manage_node.expected_wealth}]", parent=state)
            for child, situation in zip(manage_node.children, manage_node.situations):
                self.__build_options_tree(child, manage, probability * situation.probability)

        return state

    def print_decision_tree(self):
        for pre, _, node in RenderTree(self.__build_decision_tree(self.root)):
            print(f"{pre}{node.name}")

    def print_options_tree(self):
        for pre, _, node in RenderTree(self.__build_options_tree(self.root)):
            print(f"{pre}{node.name}")


if __name__ == "__main__":
    market = Market(
        stages=(
            Market.Stage(
                (Market.Situation("Благоприятная", 0.60, (1.20, 1.10, 1.07)),
                 Market.Situation("Нейтральная", 0.30, (1.05, 1.02, 1.03)),
                 Market.Situation("Негативная", 0.10, (0.80, 0.95, 1.00)))
            ),
            Market.Stage(
                (Market.Situation("Благоприятная", 0.30, (1.40, 1.15, 1.01)),
                 Market.Situation("Нейтральная", 0.20, (1.05, 1.00, 1.00)),
                 Market.Situation("Негативная", 0.50, (0.60, 0.90, 1.00)))
            ),
            Market.Stage(
                (Market.Situation("Благоприятная", 0.40, (1.15, 1.12, 1.05)),
                 Market.Situation("Нейтральная", 0.40, (1.05, 1.01, 1.01)),
                 Market.Situation("Негативная", 0.20, (0.70, 0.94, 1.00)))
            ),
        ),
        package_prices=(25, 200, 100),
        min_limits=(30, 150, 100),
        commissions=(0.04, 0.07, 0.05),
    )
    init_state = State(
        holdings_prices=(100, 800, 400),
        cash=600,
    )

    tree = StatesTree(init_state, market)

    print(" DECISION TREE ".center(100, '='))
    tree.print_decision_tree()
    print('=' * 100)