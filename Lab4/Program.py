from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from typing import Callable, Dict, Iterable, List, Optional, Tuple

SCALE = 100


def to_money(x: float) -> int:
    return int(round(x * SCALE))


def from_money(x: int) -> float:
    return x / SCALE


@dataclass(frozen=True)
class Situation:
    name: str
    probability: float
    factors: Tuple[float, float, float]


@dataclass(frozen=True)
class Market:
    stage_situations: Tuple[Tuple[Situation, ...], ...]
    package_prices: Tuple[int, int, int]
    initial_holdings: Tuple[int, int, int]
    initial_cash: int

    @property
    def n_stages(self) -> int:
        return len(self.stage_situations)

    def probabilities(self, stage: int) -> Tuple[float, ...]:
        return tuple(s.probability for s in self.stage_situations[stage])

    def n_situations(self, stage: int) -> int:
        return len(self.stage_situations[stage])


@dataclass(frozen=True)
class Portfolio:
    holdings: Tuple[int, int, int]
    cash: int

    def wealth(self, prices: Tuple[int, int, int]) -> int:
        return self.cash + sum(h * p for h, p in zip(self.holdings, prices))


@dataclass(frozen=True)
class Action:
    delta: Tuple[int, int, int]

    def is_noop(self) -> bool:
        return self.delta == (0, 0, 0)


class Criterion:
    name: str

    def aggregate(self, values: List[float], probabilities: Tuple[float, ...]) -> float:
        raise NotImplementedError


class BayesCriterion(Criterion):
    name = "Байеса"

    def aggregate(self, values, probabilities):
        return sum(v * p for v, p in zip(values, probabilities))


class WaldCriterion(Criterion):
    name = "Вальда (максимин)"

    def aggregate(self, values, probabilities):
        return min(values)


class MaximaxCriterion(Criterion):
    name = "Максимакса"

    def aggregate(self, values, probabilities):
        return max(values)


CRITERIA: Dict[str, Callable[[], Criterion]] = {
    "1": BayesCriterion,
    "2": WaldCriterion,
    "3": MaximaxCriterion,
}


class PortfolioDP:
    def __init__(self, market: Market, criterion: Criterion):
        self.market = market
        self.criterion = criterion
        self.MAX_DELTA: Optional[int] = 3
        self._solve = lru_cache(maxsize=None)(self._bellman_impl)

    def prices_for_scenario(self, scenario: Tuple[int, ...]) -> Tuple[int, int, int]:
        prices = list(self.market.package_prices)
        for t, j in enumerate(scenario):
            factors = self.market.stage_situations[t][j].factors
            for i in range(3):
                prices[i] = int(round(prices[i] * factors[i]))
        return tuple(prices)

    def iter_actions(self, portfolio: Portfolio, prices: Tuple[int, int, int]) -> Iterable[Action]:
        h1, h2, h3 = portfolio.holdings
        p1, p2, p3 = prices
        cash = portfolio.cash

        if self.MAX_DELTA is None:
            max1 = (cash + h1 * p1) // p1
            max2 = (cash + h2 * p2) // p2
            max3 = (cash + h3 * p3) // p3
            ranges = [range(0, max1 + 1), range(0, max2 + 1), range(0, max3 + 1)]
            for new in product(*ranges):
                cost = (new[0] - h1) * p1 + (new[1] - h2) * p2 + (new[2] - h3) * p3
                if cost <= cash:
                    yield Action((new[0] - h1, new[1] - h2, new[2] - h3))
        else:
            K = self.MAX_DELTA
            for dx1 in range(-h1, K + 1):
                for dx2 in range(-h2, K + 1):
                    for dx3 in range(-h3, K + 1):
                        cost = dx1 * p1 + dx2 * p2 + dx3 * p3
                        if cost <= cash:
                            yield Action((dx1, dx2, dx3))

    def apply_action(self, portfolio: Portfolio, action: Action,
                     prices: Tuple[int, int, int]) -> Portfolio:
        dx1, dx2, dx3 = action.delta
        cost = dx1 * prices[0] + dx2 * prices[1] + dx3 * prices[2]
        new_holdings = (
            portfolio.holdings[0] + dx1,
            portfolio.holdings[1] + dx2,
            portfolio.holdings[2] + dx3,
        )
        return Portfolio(new_holdings, portfolio.cash - cost)

    def _bellman_impl(self, stage: int, portfolio: Portfolio,
                      scenario: Tuple[int, ...]) -> Tuple[float, Optional[Action]]:
        if stage == self.market.n_stages:
            prices = self.prices_for_scenario(scenario)
            return float(portfolio.wealth(prices)), None

        prices = self.prices_for_scenario(scenario)
        probabilities = self.market.probabilities(stage)
        n_sit = self.market.n_situations(stage)

        best_value = float("-inf")
        best_action: Optional[Action] = None

        for action in self.iter_actions(portfolio, prices):
            after = self.apply_action(portfolio, action, prices)
            future_values: List[float] = []
            for j in range(n_sit):
                new_scenario = scenario + (j,)
                future_value, _ = self._solve(stage + 1, after, new_scenario)
                future_values.append(future_value)

            value = self.criterion.aggregate(future_values, probabilities)
            if value > best_value + 1e-9:
                best_value = value
                best_action = action

        return best_value, best_action

    def solve(self) -> Tuple[float, Portfolio, Optional[Action]]:
        start = Portfolio(self.market.initial_holdings, self.market.initial_cash)
        value, action = self._solve(0, start, ())
        return value, start, action

    def recover_policy(self) -> Dict[int, Dict[Tuple[Portfolio, Tuple[int, ...]], Optional[Action]]]:
        policy: Dict[int, Dict[Tuple[Portfolio, Tuple[int, ...]], Optional[Action]]] = {
            t: {} for t in range(self.market.n_stages)
        }
        start = Portfolio(self.market.initial_holdings, self.market.initial_cash)

        def walk(stage: int, portfolio: Portfolio, scenario: Tuple[int, ...]):
            if stage == self.market.n_stages:
                return
            key = (portfolio, scenario)
            if key in policy[stage]:
                return
            _, action = self._solve(stage, portfolio, scenario)
            policy[stage][key] = action
            if action is None:
                return
            prices = self.prices_for_scenario(scenario)
            after = self.apply_action(portfolio, action, prices)
            for j in range(self.market.n_situations(stage)):
                walk(stage + 1, after, scenario + (j,))

        walk(0, start, ())
        return policy

    def cache_info(self):
        return self._solve.cache_info()

    def cache_clear(self):
        self._solve.cache_clear()


NAMES = ("ЦБ1", "ЦБ2", "Депозит")


class Reporter:
    def __init__(self, market: Market, solver: PortfolioDP):
        self.market = market
        self.solver = solver

    def print_header(self):
        print("=" * 64)
        print("ЗАДАЧА ПОШАГОВОГО УПРАВЛЕНИЯ ПОРТФЕЛЕМ")
        print(f"Критерий: {self.solver.criterion.name}")
        print("=" * 64)

    def print_initial(self, start: Portfolio):
        prices = self.market.package_prices
        print("\nНачальный портфель:")
        for name, h, p in zip(NAMES, start.holdings, prices):
            print(f"  {name}: {h} пак. × {from_money(p):.2f} = "
                  f"{from_money(h * p):.2f} д.е.")
        print(f"  Свободные деньги: {from_money(start.cash):.2f} д.е.")
        print(f"  Богатство: {from_money(start.wealth(prices)):.2f} д.е.")

    @staticmethod
    def format_action(action: Optional[Action]) -> str:
        if action is None:
            return "—"
        if action.is_noop():
            return "без изменений"
        parts = []
        for name, d in zip(NAMES, action.delta):
            if d > 0:
                parts.append(f"{name}: купить {d} пак.")
            elif d < 0:
                parts.append(f"{name}: продать {-d} пак.")
        return "; ".join(parts)

    def print_policy(self, policy):
        print("\n" + "-" * 64)
        print("ПОЛНАЯ ОПТИМАЛЬНАЯ СТРАТЕГИЯ (по этапам и ситуациям)")
        print("-" * 64)

        start = Portfolio(self.market.initial_holdings, self.market.initial_cash)

        def walk(stage: int, portfolio: Portfolio, scenario: Tuple[int, ...],
                 prefix: str):
            if stage == self.market.n_stages:
                prices = self.solver.prices_for_scenario(scenario)
                print(f"{prefix}→ конечное богатство: "
                      f"{from_money(portfolio.wealth(prices)):.2f} д.е.")
                return

            key = (portfolio, scenario)
            action = policy[stage].get(key)
            prices = self.solver.prices_for_scenario(scenario)
            print(f"{prefix}Этап {stage + 1}: пакеты={portfolio.holdings}, "
                  f"цены={tuple(from_money(p) for p in prices)}, "
                  f"cash={from_money(portfolio.cash):.2f}")
            print(f"{prefix}  управление: {self.format_action(action)}")
            if action is None:
                return

            after = self.solver.apply_action(portfolio, action, prices)
            print(f"{prefix}  после управления: пакеты={after.holdings}, "
                  f"cash={from_money(after.cash):.2f}")

            for j, sit in enumerate(self.market.stage_situations[stage]):
                print(f"{prefix}  [если «{sit.name}» (p={sit.probability})]:")
                walk(stage + 1, after, scenario + (j,), prefix + "    ")

        walk(0, start, (), "")

    def print_summary(self, value: float):
        info = self.solver.cache_info()
        print("\n" + "-" * 64)
        print(f"Оптимальное значение функции Беллмана: {value:.2f} д.е.")
        print(f"Состояний в кэше: {info.currsize}")
        print(f"Попаданий в кэш: {info.hits}, промахов: {info.misses}")
        if info.hits + info.misses > 0:
            ratio = info.hits / (info.hits + info.misses) * 100
            print(f"Эффективность кэша: {ratio:.1f}%")
        print("-" * 64)


def build_market() -> Market:
    return Market(
        stage_situations=(
            (
                Situation("Благоприятная", 0.60, (1.20, 1.10, 1.07)),
                Situation("Нейтральная",   0.30, (1.05, 1.02, 1.03)),
                Situation("Негативная",    0.10, (0.80, 0.95, 1.00)),
            ),
            (
                Situation("Благоприятная", 0.30, (1.40, 1.15, 1.01)),
                Situation("Нейтральная",   0.20, (1.05, 1.00, 1.00)),
                Situation("Негативная",    0.50, (0.60, 0.90, 1.00)),
            ),
            (
                Situation("Благоприятная", 0.40, (1.15, 1.12, 1.05)),
                Situation("Нейтральная",   0.40, (1.05, 1.01, 1.01)),
                Situation("Негативная",    0.20, (0.70, 0.94, 1.00)),
            ),
        ),
        package_prices=(to_money(25), to_money(200), to_money(100)),
        initial_holdings=(4, 4, 4),
        initial_cash=to_money(600),
    )


def main():
    print("Выберите критерий принятия решений:")
    print("  1 - Байеса")
    print("  2 - Вальда (максимин)")
    print("  3 - Максимакса")

    choice = input("Ваш выбор: ").strip()
    if choice not in CRITERIA:
        print("Ошибка: некорректный выбор.")
        return

    market = build_market()
    criterion = CRITERIA[choice]()
    solver = PortfolioDP(market, criterion)

    value, start, action = solver.solve()

    reporter = Reporter(market, solver)
    reporter.print_header()
    reporter.print_initial(start)

    print("\nОптимальное управление на ПЕРВОМ этапе:")
    print(f"  {reporter.format_action(action)}")

    policy = solver.recover_policy()
    reporter.print_policy(policy)
    reporter.print_summary(value)


if __name__ == "__main__":
    main()