import unittest
from itertools import product

from Lab4.Program import Market, State, Solver, Money


def brute_force_value(market: Market, state: State, stage: int = 0) -> Money:
    """Полный перебор всех допустимых управлений и сценариев (для маленьких задач)."""
    if stage == market.n_stages:
        return state.wealth

    best = None
    for manage_state in brute_force_manage_states(market, state):
        total = Money.zero()
        valid = False
        for situation in market.stages[stage].situations:
            next_state = manage_state.apply_situation(situation.factors)
            if any(
                next_state.holdings_prices[i] < market.min_limits[i]
                for i in range(market.n_holdings)
            ):
                continue
            valid = True
            total = total + brute_force_value(market, next_state, stage + 1) * situation.probability
        if valid and (best is None or total > best):
            best = total
    return best if best is not None else Money.zero()


def brute_force_manage_states(market: Market, state: State):
    """Простой перебор всех комбинаций пакетов (без DFS-отсечения) — для проверки."""
    options = []
    for holding, package_price, min_limit, commission in zip(
        state.holdings_prices, market.package_prices, market.min_limits, market.commissions
    ):
        min_packages = max(
            (min_limit.kopecks - holding.kopecks + package_price.kopecks - 1) // package_price.kopecks,
            -holding.kopecks // package_price.kopecks,
        )
        max_packages = state.cash.kopecks // int(package_price.kopecks * (1 + commission))
        options.append(range(min_packages, max_packages + 1))

    for combination in product(*options):
        new_holdings = tuple(
            Money(kopecks=holding.kopecks + delta * package_price.kopecks)
            for holding, delta, package_price in zip(state.holdings_prices, combination, market.package_prices)
        )
        cash_delta = sum(
            -delta * int(package_price.kopecks * (1 + commission))
            if delta >= 0
            else -delta * int(package_price.kopecks * (1 - commission))
            for delta, package_price, commission in zip(combination, market.package_prices, market.commissions)
        )
        new_cash = Money(kopecks=state.cash.kopecks + cash_delta)
        if new_cash.kopecks < 0:
            continue
        yield State(holdings_prices=new_holdings, cash=new_cash)


class TestVariant(unittest.TestCase):
    """Тесты на данные варианта №11 (3 этапа, 3 актива, комиссии, min_limits)."""

    def setUp(self):
        self.market = Market.from_rubles(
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
        self.init_state = State.from_rubles(holdings_prices=(100, 800, 400), cash=600)

    def test_variant_expected_wealth(self):
        """Ожидаемый капитал из начального состояния (ручной расчёт: 2031.45 д.е.)."""
        solver = Solver(self.market, self.init_state)
        value = solver._Solver__value(0, self.init_state)
        self.assertAlmostEqual(value.rubles, 2031.45, places=2)

    def test_variant_first_manage(self):
        """Оптимальное первое управление: (+2, 0, +5) пакетов."""
        solver = Solver(self.market, self.init_state)
        best_manage = solver._Solver__policy[(0, self.init_state)]
        self.assertEqual(
            best_manage.holdings_prices,
            tuple(Money.from_rubles(p) for p in (150, 800, 900)),
        )
        self.assertEqual(best_manage.cash, Money.from_rubles(23))

    def test_variant_second_stage_manage_zero(self):
        """На этапе 2 во всех трёх состояниях оптимально ничего не менять."""
        solver = Solver(self.market, self.init_state)
        best_manage = solver._Solver__policy[(0, self.init_state)]
        for situation in self.market.stages[1].situations:
            next_state = best_manage.apply_situation(situation.factors)
            manage_stage_2 = solver._Solver__policy[(1, next_state)]
            self.assertEqual(manage_stage_2, next_state, msg=f"Этап 2, ситуация {situation.name}")

    def test_variant_third_stage_manage_zero(self):
        """На этапе 3 во всех состояниях оптимально ничего не менять."""
        solver = Solver(self.market, self.init_state)
        first_manage = solver._Solver__policy[(0, self.init_state)]
        for situation_1 in self.market.stages[0].situations:
            state_2 = first_manage.apply_situation(situation_1.factors)
            second_manage = solver._Solver__policy[(1, state_2)]
            for situation_2 in self.market.stages[1].situations:
                state_3 = second_manage.apply_situation(situation_2.factors)
                if any(
                    state_3.holdings_prices[i] < self.market.min_limits[i]
                    for i in range(self.market.n_holdings)
                ):
                    continue
                manage_stage_3 = solver._Solver__policy[(2, state_3)]
                self.assertEqual(manage_stage_3, state_3, msg=f"Этап 3, состояние {state_3}")

    def test_variant_min_limits_respected(self):
        """Во всех состояниях n_i >= L_i и c >= 0."""
        solver = Solver(self.market, self.init_state)
        state = self.init_state
        for stage_idx in range(self.market.n_stages):
            manage_state = solver._Solver__policy[(stage_idx, state)]
            self.assertGreaterEqual(manage_state.cash.kopecks, 0)
            for i in range(self.market.n_holdings):
                self.assertGreaterEqual(
                    manage_state.holdings_prices[i].kopecks,
                    self.market.min_limits[i].kopecks,
                )
            state = manage_state.apply_situation(self.market.stages[stage_idx].situations[0].factors)


class TestBruteForceComparison(unittest.TestCase):
    """Сравнение DP с полным перебором на маленькой многоэтапной задаче."""

    def test_two_stage_two_assets(self):
        """
        2 этапа, 2 актива, 2 ситуации на этап, комиссии 0, min_limits 0.
        DP должен совпасть с полным перебором.
        """
        market = Market.from_rubles(
            stages=(
                Market.Stage(
                    (Market.Situation("Рост1", 0.5, (1.5, 1.0)),
                     Market.Situation("Рост2", 0.5, (1.0, 1.5)))
                ),
                Market.Stage(
                    (Market.Situation("Рост1", 0.5, (2.0, 1.0)),
                     Market.Situation("Рост2", 0.5, (1.0, 2.0)))
                ),
            ),
            package_prices=(50, 50),
            min_limits=(0, 0),
            commissions=(0.0, 0.0),
        )
        init_state = State.from_rubles(holdings_prices=(50, 50), cash=100)

        solver = Solver(market, init_state)
        dp_value = solver._Solver__value(0, init_state)
        brute = brute_force_value(market, init_state)
        self.assertEqual(dp_value, brute)


class TestEdgeCases(unittest.TestCase):
    """Краевые случаи."""

    def test_zero_portfolio(self):
        """Нулевой портфель: доход 0, управление не меняет состояние."""
        market = Market.from_rubles(
            stages=(Market.Stage((Market.Situation("Рост", 1.0, (1.5, 1.5)),)),),
            package_prices=(100, 100),
            min_limits=(0, 0),
            commissions=(0.0, 0.0),
        )
        init_state = State.from_rubles(holdings_prices=(0, 0), cash=0)
        solver = Solver(market, init_state)
        self.assertEqual(solver._Solver__value(0, init_state), Money.zero())
        self.assertEqual(solver._Solver__policy[(0, init_state)], init_state)

    def test_zero_return(self):
        """Нулевая доходность и нулевая комиссия: капитал не меняется."""
        market = Market.from_rubles(
            stages=(Market.Stage((Market.Situation("Стагнация", 1.0, (1.0, 1.0)),)),),
            package_prices=(100, 100),
            min_limits=(0, 0),
            commissions=(0.0, 0.0),
        )
        init_state = State.from_rubles(holdings_prices=(100, 100), cash=100)
        solver = Solver(market, init_state)
        self.assertEqual(solver._Solver__value(0, init_state), Money.from_rubles(300))

    def test_no_loan_constraint(self):
        """Запрет кредита: без продажи нельзя купить актив."""
        market = Market.from_rubles(
            stages=(Market.Stage((Market.Situation("Рост", 1.0, (1.5, 1.0)),)),),
            package_prices=(100, 100),
            min_limits=(0, 0),
            commissions=(0.0, 0.0),
        )
        init_state = State.from_rubles(holdings_prices=(100, 0), cash=0)
        solver = Solver(market, init_state)
        self.assertEqual(solver._Solver__value(0, init_state), Money.from_rubles(150))
        best = solver._Solver__policy[(0, init_state)]
        self.assertEqual(best.holdings_prices, tuple(Money.from_rubles(p) for p in (100, 0)))
        self.assertEqual(best.cash, Money.zero())

    def test_buy_with_commission(self):
        """Покупка с комиссией: кэш 110, пакет 100, комиссия 10% → покупаем 1 пакет."""
        market = Market.from_rubles(
            stages=(Market.Stage((Market.Situation("Ноль", 1.0, (1.2, 1.0)),)),),
            package_prices=(100, 100),
            min_limits=(0, 0),
            commissions=(0.10, 0.0),
        )
        init_state = State.from_rubles(holdings_prices=(0, 0), cash=110)
        solver = Solver(market, init_state)
        best = solver._Solver__policy[(0, init_state)]
        self.assertEqual(best.holdings_prices, tuple(Money.from_rubles(p) for p in (100, 0)))
        self.assertEqual(best.cash, Money.zero())
        self.assertEqual(solver._Solver__value(0, init_state), Money.from_rubles(120))

    def test_cannot_buy_with_commission(self):
        """Недостаточно кэша на покупку с комиссией: 100 < 110."""
        market = Market.from_rubles(
            stages=(Market.Stage((Market.Situation("Ноль", 1.0, (1.0, 1.0)),)),),
            package_prices=(100, 100),
            min_limits=(0, 0),
            commissions=(0.10, 0.0),
        )
        init_state = State.from_rubles(holdings_prices=(0, 0), cash=100)
        solver = Solver(market, init_state)
        best = solver._Solver__policy[(0, init_state)]
        self.assertEqual(best.holdings_prices, tuple(Money.from_rubles(p) for p in (0, 0)))
        self.assertEqual(best.cash, Money.from_rubles(100))
        self.assertEqual(solver._Solver__value(0, init_state), Money.from_rubles(100))

    def test_sell_with_commission(self):
        """Продажа с комиссией: ЦБ1 падает (0.5), комиссия 10% → продать выгоднее."""
        market = Market.from_rubles(
            stages=(Market.Stage((Market.Situation("Падение", 1.0, (0.5, 1.0)),)),),
            package_prices=(100, 100),
            min_limits=(0, 0),
            commissions=(0.10, 0.0),
        )
        init_state = State.from_rubles(holdings_prices=(100, 0), cash=0)
        solver = Solver(market, init_state)
        best = solver._Solver__policy[(0, init_state)]
        self.assertEqual(best.holdings_prices, tuple(Money.from_rubles(p) for p in (0, 0)))
        self.assertEqual(best.cash, Money.from_rubles(90))
        self.assertEqual(solver._Solver__value(0, init_state), Money.from_rubles(90))

    def test_min_limit_blocks_sell(self):
        """Нельзя продать ниже минимального лимита: ЦБ1=50, лимит=50, пакет=50."""
        market = Market.from_rubles(
            stages=(Market.Stage((Market.Situation("Падение", 1.0, (0.5, 1.0)),)),),
            package_prices=(50, 100),
            min_limits=(50, 0),
            commissions=(0.0, 0.0),
        )
        init_state = State.from_rubles(holdings_prices=(50, 0), cash=0)
        solver = Solver(market, init_state)
        best = solver._Solver__policy[(0, init_state)]
        self.assertEqual(best.holdings_prices, tuple(Money.from_rubles(p) for p in (50, 0)))
        self.assertEqual(best.cash, Money.zero())

    def test_min_limit_blocks_sell(self):
        """
        Нельзя продать ниже минимального лимита.
        ЦБ1: 50. Лимит: 25. Пакет: 50. Продать 1 пакет нельзя (останется 0 < 25).
        ЦБ1 падает (0.5). Ожидается: оставить, итог = 25.
        """
        market = Market.from_rubles(
            stages=(Market.Stage((Market.Situation("Падение", 1.0, (0.5, 1.0)),)),),
            package_prices=(50, 100),
            min_limits=(25, 0),  # было (50, 0)
            commissions=(0.0, 0.0),
        )
        init_state = State.from_rubles(holdings_prices=(50, 0), cash=0)
        solver = Solver(market, init_state)
        best = solver._Solver__policy[(0, init_state)]
        self.assertEqual(best.holdings_prices, tuple(Money.from_rubles(p) for p in (50, 0)))
        self.assertEqual(best.cash, Money.zero())
        self.assertEqual(solver._Solver__value(0, init_state), Money.from_rubles(25))

    def test_sell_to_buy(self):
        """Продажа одного актива для покупки другого за один шаг."""
        market = Market.from_rubles(
            stages=(Market.Stage((Market.Situation("Рост ЦБ2", 1.0, (1.0, 2.0)),)),),
            package_prices=(100, 100),
            min_limits=(0, 0),
            commissions=(0.0, 0.0),
        )
        init_state = State.from_rubles(holdings_prices=(100, 0), cash=0)
        solver = Solver(market, init_state)
        best = solver._Solver__policy[(0, init_state)]
        print(best)
        self.assertEqual(best.holdings_prices, tuple(Money.from_rubles(p) for p in (0, 100)))
        self.assertEqual(best.cash, Money.zero())
        self.assertEqual(solver._Solver__value(0, init_state), Money.from_rubles(200))


class TestMarketValidation(unittest.TestCase):
    """Валидация Market."""

    def test_invalid_factors_length(self):
        """Число факторов не совпадает с числом активов."""
        with self.assertRaises(ValueError):
            Market.from_rubles(
                stages=(Market.Stage((Market.Situation("Ошибка", 1.0, (1.1, 1.1, 1.1)),)),),
                package_prices=(100, 100),
                min_limits=(0, 0),
                commissions=(0.0, 0.0),
            )

    def test_invalid_limits_length(self):
        """Некорректная длина min_limits."""
        with self.assertRaises(ValueError):
            Market.from_rubles(
                stages=(Market.Stage((Market.Situation("OK", 1.0, (1.0, 1.0)),)),),
                package_prices=(100, 100),
                min_limits=(0, 0, 0),
                commissions=(0.0, 0.0),
            )

    def test_invalid_commissions_length(self):
        """Некорректная длина commissions."""
        with self.assertRaises(ValueError):
            Market.from_rubles(
                stages=(Market.Stage((Market.Situation("OK", 1.0, (1.0, 1.0)),)),),
                package_prices=(100, 100),
                min_limits=(0, 0),
                commissions=(0.0, 0.0, 0.0),
            )


if __name__ == '__main__':
    unittest.main()