from dataclasses import dataclass, field
from itertools import product
from typing import List, Tuple, Optional

from anytree import Node, RenderTree

ACCURACY = 1


def to_money(x: float) -> int:
    return int(round(x * ACCURACY))


def from_money(x: int) -> float:
    return x / ACCURACY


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
        return f"{', '.join(map(str, self.holdings_prices))} total {self.wealth}"


@dataclass
class StateNode:
    state: State
    best_child_idx: Optional[int] = None
    mx_wealth: Optional[int] = None
    children: List['StateNode'] = field(default_factory=list)
    situations: List[Market.Situation] = field(default_factory=list)


@dataclass
class StatesTree:
    def __init__(self, initial_state: State, market: Market):
        self.market = market
        self.nodes = self.__build(initial_state)
        self.root = self.nodes[0][initial_state]
        self.__calculate_mx_wealth()

    def __build(self, initial_state: State) -> List[dict]:
        nodes = [dict() for _ in range(self.market.n_stages * 2 + 1)]
        nodes[0][initial_state] = StateNode(state=initial_state)

        for i in range(self.market.n_stages):
            print(f"build {i * 2 + 1} layer")
            for state, node in nodes[i * 2].items():
                for new_state in self.__get_manage_states(node):
                    if new_state not in nodes[i * 2 + 1]:
                        nodes[i * 2 + 1][new_state] = StateNode(state=new_state)
                    node.children.append(nodes[i * 2 + 1][new_state])
            print(f"{i * 2 + 1} layer size {len(nodes[i * 2 + 1])}")

            stage_situations = self.market.stages[i].situations
            print(f"build {i * 2 + 2} layer")
            for state, node in nodes[i * 2 + 1].items():
                for situation in stage_situations:
                    new_holdings = tuple(int(h * f) for h, f in zip(state.holdings_prices, situation.factors))
                    new_state = State(holdings_prices=new_holdings, cash=state.cash)
                    if new_state not in nodes[i * 2 + 2]:
                        nodes[i * 2 + 2][new_state] = StateNode(state=new_state)
                    node.children.append(nodes[i * 2 + 2][new_state])
                    node.situations.append(situation)

            print(f"{i * 2 + 2} layer size {len(nodes[i * 2 + 2])}")

        return nodes

    def __calculate_mx_wealth(self):
        for node in self.nodes[self.market.n_stages * 2].values():
            node.mx_wealth = node.state.wealth

        for i in range(self.market.n_stages - 1, -1, -1):
            for node in self.nodes[i * 2 + 1].values():
                node.mx_wealth = 0
                for child, situation in zip(node.children, node.situations):
                    node.mx_wealth += child.mx_wealth * situation.probability

            for node in self.nodes[i * 2].values():
                best_child_idx = None
                for i in range(len(node.children)):
                    if best_child_idx is None or node.children[i].mx_wealth > node.children[best_child_idx].mx_wealth:
                        best_child_idx = i
                node.best_child_idx = best_child_idx
                node.mx_wealth = node.children[best_child_idx].mx_wealth


    def __get_manage_states(self, state_node: StateNode) -> List[State]:
        offsets = self.market.package_prices
        holdings = state_node.state.holdings_prices

        all_cash = state_node.state.cash + sum(h // o * o for h, o in zip(holdings, offsets))
        min_values = [h % o for h, o in zip(holdings, offsets)]
        max_values = [all_cash // o * o for o in offsets]

        holding_price_options = [
            range(mn, mx + 1, offset)
            for mn, mx, offset in zip(min_values, max_values, offsets)
        ]

        result = []
        for combination in product(*holding_price_options):
            cash = state_node.state.cash - sum(c - h for c, h in zip(combination, holdings))
            if cash >= 0:
                result.append(State(holdings_prices=tuple(combination), cash=cash))
        return result

    def build_decision_tree(self, state_node: StateNode, parent: Optional[Node] = None) -> Node:
        state = Node(f"State {state_node.state}", parent=parent)
        if state_node.best_child_idx is None:
            return state

        best_child = state_node.children[state_node.best_child_idx]
        manage = Node(f"Manage {best_child.state}", parent=state)

        for situation_node, sit in zip(best_child.children, best_child.situations):
            self.build_decision_tree(situation_node, manage)

        return state


    def print_result(self):

        for pre, _, node in RenderTree(self.build_decision_tree(self.root)):
            print(f"{pre}{node.name}")


class BayesCriterion:
    name = "Критерий Байеса"

    def __call__(self, values, probabilities):
        return sum(v * p for v, p in zip(values, probabilities))


if __name__ == "__main__":
    market = Market(
        stages=(
            Market.Stage(
                (Market.Situation("Благоприятная", 0.60, (1.20, 1.10)),
                 Market.Situation("Нейтральная", 0.30, (1.05, 1.02)),
                 Market.Situation("Негативная", 0.10, (0.80, 0.95)))
            ),
            Market.Stage(
                (Market.Situation("Благоприятная", 0.30, (1.40, 1.15)),
                 Market.Situation("Нейтральная", 0.20, (1.05, 1.00)),
                 Market.Situation("Негативная", 0.50, (0.60, 0.90)))
            ),
        ),
        package_prices=(to_money(25), to_money(200)),
    )

    init_state = State(
        holdings_prices=(to_money(100), to_money(800)),
        cash=to_money(600),
    )
    tree = StatesTree(init_state, market)
    tree.print_result()