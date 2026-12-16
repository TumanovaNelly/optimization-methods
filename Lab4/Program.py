import time
import tracemalloc
from dataclasses import dataclass
from functools import cache
from typing import Dict, Tuple, Optional

from anytree import Node, RenderTree
from anytree.exporter import DotExporter

from color_print import *


@dataclass(frozen=True)
class Money:
    kopecks: int

    @classmethod
    def from_rubles(cls, rubles: float) -> 'Money':
        return cls(kopecks=round(rubles * 100))

    @classmethod
    def zero(cls) -> 'Money':
        return cls(kopecks=0)

    @property
    def rubles(self) -> float:
        return self.kopecks / 100

    def __add__(self, other: 'Money') -> 'Money':
        return Money(kopecks=self.kopecks + other.kopecks)

    def __sub__(self, other: 'Money') -> 'Money':
        return Money(kopecks=self.kopecks - other.kopecks)

    def __mul__(self, factor: float) -> 'Money':
        return Money(kopecks=round(self.kopecks * factor))

    def __rmul__(self, factor: float) -> 'Money':
        return self.__mul__(factor)

    def __floordiv__(self, other: 'Money') -> int:
        return self.kopecks // other.kopecks

    def __mod__(self, other: 'Money') -> 'Money':
        return Money(kopecks=self.kopecks % other.kopecks)

    def __neg__(self) -> 'Money':
        return Money(kopecks=-self.kopecks)

    def __lt__(self, other: 'Money') -> bool:
        return self.kopecks < other.kopecks

    def __le__(self, other: 'Money') -> bool:
        return self.kopecks <= other.kopecks

    def __gt__(self, other: 'Money') -> bool:
        return self.kopecks > other.kopecks

    def __ge__(self, other: 'Money') -> bool:
        return self.kopecks >= other.kopecks

    def __str__(self) -> str:
        return f"{self.kopecks / 100:.2f}"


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
    package_prices: Tuple[Money, ...]
    min_limits: Tuple[Money, ...]
    commissions: Tuple[float, ...]

    @classmethod
    def from_rubles(cls,
                    stages: Tuple['Market.Stage', ...],
                    package_prices: Tuple[float, ...],
                    min_limits: Tuple[float, ...],
                    commissions: Tuple[float, ...]) -> 'Market':
        return cls(
            stages=stages,
            package_prices=tuple(Money.from_rubles(price) for price in package_prices),
            min_limits=tuple(Money.from_rubles(limit) for limit in min_limits),
            commissions=commissions,
        )

    def __post_init__(self):
        n_holdings = self.n_holdings
        for stage in self.stages:
            for situation in stage.situations:
                if n_holdings != len(situation.factors):
                    raise ValueError("Uneven number of holdings.")
        if len(self.package_prices) != n_holdings:
            raise ValueError("The number of package prices is not comparable to the number of holdings.")
        if len(self.min_limits) != n_holdings:
            raise ValueError("The number of minimum limits is not comparable to the number of holdings.")
        if len(self.commissions) != n_holdings:
            raise ValueError("The number of commissions is not comparable to the number of holdings.")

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
    holdings_prices: Tuple[Money, ...]
    cash: Money

    @classmethod
    def from_rubles(cls, holdings_prices: Tuple[float, ...], cash: float) -> 'State':
        return cls(
            holdings_prices=tuple(Money.from_rubles(price) for price in holdings_prices),
            cash=Money.from_rubles(cash),
        )

    @property
    def wealth(self) -> Money:
        return self.cash + sum(self.holdings_prices, Money.zero())

    def apply_situation(self, factors: Tuple[float, ...]) -> 'State':
        return State(
            holdings_prices=tuple(
                holding * factor
                for holding, factor in zip(self.holdings_prices, factors)
            ),
            cash=self.cash,
        )

    def __str__(self) -> str:
        holdings_rubles = ', '.join(str(price) for price in self.holdings_prices)
        return f"holdings ({holdings_rubles}) + cash ({self.cash})"


class Solver:
    def __init__(self, market: Market, initial_state: State):
        self.market = market
        self.initial_state = initial_state

        accum_average_factors = [
            [0.0 for _ in range(self.market.n_holdings)]
            for _ in range(self.market.n_stages)
        ]
        for stage_idx in range(self.market.n_stages - 1, -1, -1):
            for holding_idx in range(self.market.n_holdings):
                accum_average_factors[stage_idx][holding_idx] += sum(
                    situation.factors[holding_idx] * situation.probability
                    for situation in self.market.stages[stage_idx].situations
                )
                if stage_idx + 1 < self.market.n_stages:
                    accum_average_factors[stage_idx][holding_idx] *= accum_average_factors[stage_idx + 1][holding_idx]

        commissions_losses = [
            commission * price
            for commission, price in zip(self.market.commissions, self.market.package_prices)
        ]
        package_losses = [
            [
                (accum_factor - 1.0) * price
                for accum_factor, price in zip(accum_average_factors[stage_idx], self.market.package_prices)
            ]
            for stage_idx in range(self.market.n_stages)
        ]
        self.__packages_buy_is_profitable = [
            [
                p_loss - c_loss >= Money.zero()
                for p_loss, c_loss in zip(package_losses[stage_idx], commissions_losses)
            ]
            for stage_idx in range(self.market.n_stages)
        ]
        self.__packages_sell_is_profitable = [
            [
                p_loss + c_loss <= Money.zero()
                for p_loss, c_loss in zip(package_losses[stage_idx], commissions_losses)
            ]
            for stage_idx in range(self.market.n_stages)
        ]

        self.__policy: Dict[Tuple[int, State], Optional[State]] = {}
        self.__value = cache(self.__value_uncached)
        self.__value(0, initial_state)
        self.__decision_tree_root = None

    def __value_uncached(self, stage: int, state: State) -> Money:
        if stage == self.market.n_stages:
            return state.wealth

        adjusted_state = self.__adjust_state_to_min_limits(state)
        if adjusted_state is None:
            return Money.zero()

        best_value: Optional[Money] = None
        best_manage: Optional[State] = None

        for manage_state in self.__manage_states(stage, adjusted_state):
            total_value = Money.zero()
            all_valid_situation = True

            for situation in self.market.stages[stage].situations:
                next_state = manage_state.apply_situation(situation.factors)
                adjusted_next_state = self.__adjust_state_to_min_limits(next_state)
                if adjusted_next_state is None:
                    all_valid_situation = False
                    break
                total_value = total_value + self.__value(stage + 1, adjusted_next_state) * situation.probability

            if all_valid_situation and (best_value is None or total_value > best_value):
                best_value = total_value
                best_manage = manage_state

        self.__policy[(stage, state)] = best_manage
        return best_value if best_value is not None else Money.zero()

    def __adjust_state_to_min_limits(self, state: State) -> Optional[State]:
        buy_cost = Money.zero()
        new_holdings = []

        for holding, min_limit, price, commission in zip(
            state.holdings_prices,
            self.market.min_limits,
            self.market.package_prices,
            self.market.commissions,
        ):
            if holding >= min_limit:
                new_holdings.append(holding)
                continue
            packages_to_buy = (min_limit - holding) // price + 1
            cost = packages_to_buy * price * (1 + commission)
            buy_cost = buy_cost + cost
            new_holdings.append(holding + packages_to_buy * price)

        if state.cash < buy_cost:
            return None
        return State(
            holdings_prices=tuple(new_holdings),
            cash=state.cash - buy_cost,
        )

    def __manage_states(self, stage: int, state: State):
        sell_is_profitable = self.__packages_sell_is_profitable[stage]
        buy_is_profitable = self.__packages_buy_is_profitable[stage]
        package_prices = self.market.package_prices
        min_limits = self.market.min_limits
        commissions = self.market.commissions
        holdings = state.holdings_prices
        cash = state.cash

        min_values = [
            (min_limit + (holding - min_limit) % package_price) if sell_is_prof else holding
            for holding, package_price, min_limit, sell_is_prof in zip(
                holdings, package_prices, min_limits, sell_is_profitable
            )
        ]
        sale_benefit = [
            (holding - min_limit) // package_price * (package_price * (1 - commission))
            for holding, package_price, commission, min_limit in zip(
                holdings, package_prices, commissions, min_limits
            )
        ]
        all_benefit = sum(sale_benefit, Money.zero()) + cash
        purchase_money = [all_benefit - benefit for benefit in sale_benefit]
        max_values = [
            (holding + money // (package_price * (1 + commission)) * package_price) if buy_is_prof else holding
            for holding, package_price, commission, money, buy_is_prof in zip(
                holdings, package_prices, commissions, purchase_money, buy_is_profitable
            )
        ]

        holding_options = []
        for holding_idx in range(len(holdings)):
            package_price = package_prices[holding_idx]
            commission = commissions[holding_idx]
            buy_cost = package_price * (1 + commission)
            sell_gain = package_price * (1 - commission)
            options = []
            for new_holding in range(
                min_values[holding_idx].kopecks,
                max_values[holding_idx].kopecks + 1,
                package_price.kopecks,
            ):
                package_difference = (new_holding - holdings[holding_idx].kopecks) // package_price.kopecks
                cash_delta = (
                    -package_difference * buy_cost
                    if package_difference >= 0
                    else -package_difference * sell_gain
                )
                options.append((Money(kopecks=new_holding), cash_delta))
            options.sort(key=lambda option: -option[1].kopecks)
            holding_options.append(options)

        chosen_holdings = [Money.zero()] * len(holdings)

        def dfs(holding_idx, current_cash):
            if holding_idx == len(holdings):
                yield State(
                    holdings_prices=tuple(chosen_holdings),
                    cash=current_cash,
                )
                return

            for new_holding, cash_delta in holding_options[holding_idx]:
                next_cash = current_cash + cash_delta
                if next_cash < Money.zero():
                    continue
                chosen_holdings[holding_idx] = new_holding
                yield from dfs(holding_idx + 1, next_cash)

        yield from dfs(0, cash)

    def __build_decision_tree(self, stage: int, state: State, parent_node: Optional['Node'],
                              current_probability: float):
        color_func = error if state.wealth < self.initial_state.wealth else success
        node = Node(
            f"State {state} = wealth {color_func(state.wealth)} "
            f"prob. {current_probability * 100:.2f}%",
            parent=parent_node,
        )
        if stage == self.market.n_stages:
            return node

        manage_state = self.__policy.get((stage, state))
        if manage_state is None:
            return node
        manage_node = Node(
            f"Manage {manage_state} [expected wealth {self.__value(stage, state)}]",
            parent=node,
        )
        for situation in self.market.stages[stage].situations:
            next_state = manage_state.apply_situation(situation.factors)
            adjusted_next_state = self.__adjust_state_to_min_limits(next_state)
            if adjusted_next_state is None:
                continue
            self.__build_decision_tree(
                stage + 1,
                adjusted_next_state,
                manage_node,
                current_probability * situation.probability,
            )
        return node

    def __get_decision_tree_root(self):
        if self.__decision_tree_root is None:
            self.__decision_tree_root = self.__build_decision_tree(0, self.initial_state, None, 1.0)
        return self.__decision_tree_root

    def print_decision_tree(self):
        for pre, _, node in RenderTree(self.__get_decision_tree_root()):
            print(f"{pre}{node.name}")

    def save_decision_tree(self, filename: str):
        DotExporter(self.__get_decision_tree_root()).to_dotfile(filename)


if __name__ == "__main__":
    market = Market.from_rubles(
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
    init_state = State.from_rubles(
        holdings_prices=(100, 800, 400),
        cash=600,
    )

    # --- время ---
    t0 = time.perf_counter()
    solver = Solver(market, init_state)
    elapsed = time.perf_counter() - t0
    print(f"time = {elapsed:.3f} s")

    # --- память ---
    tracemalloc.start()
    solver_mem = Solver(market, init_state)
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(f"peak = {peak / 1024 / 1024:.2f} MB")

    print(" DECISION TREE ".center(100, '='))
    solver.print_decision_tree()
    print('=' * 100)

