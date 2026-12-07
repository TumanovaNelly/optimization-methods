from dataclasses import dataclass, field
from itertools import product
from typing import List, Tuple, Optional

from anytree import Node, RenderTree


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

    def __post_init__(self):
        n_holdings = self.n_holdings
        for stage in self.stages:
            for situation in stage.situations:
                if n_holdings != len(situation.factors):
                    raise ValueError("Uneven number of holdings")
        if len(self.package_prices) != n_holdings:
            raise ValueError("The number of package prices is not comparable to the number of holdings")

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
        return f"holdings ({', '.join(map(str, self.holdings_prices))}) + cash ({self.cash}) = wealth {self.wealth}"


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
        self.__calculate_expected_wealth()

    def __build(self, initial_state: State) -> List[dict]:
        nodes = [dict() for _ in range(self.market.n_stages * 2 + 1)]
        nodes[0][initial_state] = SituationNode(state=initial_state)

        for i in range(self.market.n_stages):
            for state, node in nodes[i * 2].items():
                for new_state in self.__get_manage_states(node):
                    if new_state not in nodes[i * 2 + 1]:
                        nodes[i * 2 + 1][new_state] = ManageNode(state=new_state)
                    node.manages.append(nodes[i * 2 + 1][new_state])
            print(f"{i * 2 + 1} layer size {len(nodes[i * 2 + 1])}")

            stage_situations = self.market.stages[i].situations
            for state, node in nodes[i * 2 + 1].items():
                for situation in stage_situations:
                    new_holdings = tuple(int(h * f) for h, f in zip(state.holdings_prices, situation.factors))
                    new_state = State(holdings_prices=new_holdings, cash=state.cash)
                    if new_state not in nodes[i * 2 + 2]:
                        nodes[i * 2 + 2][new_state] = SituationNode(state=new_state)
                    node.children.append(nodes[i * 2 + 2][new_state])
                    node.situations.append(situation)

            print(f"{i * 2 + 2} layer size {len(nodes[i * 2 + 2])}")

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


    def __get_manage_states(self, situation_node: SituationNode) -> List[State]:
        offsets = self.market.package_prices
        holdings = situation_node.state.holdings_prices

        all_cash = situation_node.state.cash + sum(h // o * o for h, o in zip(holdings, offsets))
        min_values = [h % o for h, o in zip(holdings, offsets)]
        max_values = [all_cash // o * o for o in offsets]

        holding_price_options = [
            range(mn, mx + 1, offset)
            for mn, mx, offset in zip(min_values, max_values, offsets)
        ]

        result = []
        for combination in product(*holding_price_options):
            cash = situation_node.state.cash - sum(c - h for c, h in zip(combination, holdings))
            if cash >= 0:
                result.append(State(holdings_prices=tuple(combination), cash=cash))
        return result

    def __build_decision_tree(self, situation_node: SituationNode, parent: Optional[Node] = None) -> Node:
        state = Node(f"State {situation_node.state} [expected wealth {situation_node.expected_wealth}]", parent=parent)
        if situation_node.best_manage is None:
            return state

        manage = Node(f"Manage {situation_node.best_manage.state} [expected wealth {situation_node.best_manage.expected_wealth}]", parent=state)

        for child, situation in zip(situation_node.best_manage.children, situation_node.best_manage.situations):
            self.__build_decision_tree(child, manage)

        return state

    def __build_options_tree(self, situation_node: SituationNode, parent: Optional[Node] = None) -> Node:
        state = Node(f"State {situation_node.state} [expected wealth {situation_node.expected_wealth}]", parent=parent)
        if len(situation_node.manages) == 0:
            return state

        for manage_node in situation_node.manages:
            manage = Node(f"Manage {manage_node.state} [expected wealth {manage_node.expected_wealth}]", parent=state)
            for child, situation in zip(manage_node.children, manage_node.situations):
                self.__build_options_tree(child, manage)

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
                (Market.Situation("Рост", 1.00, (2.0, 1.0, 1.0)),)
            ),
        ),
        package_prices=(25, 200, 100)
    )
    init_state = State(
        holdings_prices=(100, 800, 400),
        cash=600,
    )


    tree = StatesTree(init_state, market)

    print()
    tree.print_decision_tree()