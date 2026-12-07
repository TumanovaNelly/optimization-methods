import unittest
from Lab4.Program import Market, State, StatesTree


class TestStatesTree(unittest.TestCase):

    def test_manual_calculation_base(self):
        """
        1 этап, 1 ситуация (рост ЦБ1 в 2 раза, ЦБ2 без изменений).
        Комиссии: 0%, min_limits: 0. Пакеты: (25, 200).
        Начало: x1=100, x2=800, c=600. Итог: 1900 * 2 = 3800.
        Ожидается: продать всё и купить ЦБ1 на 1900. Пакет 25 делит 1900 нацело.
        """
        market = Market(
            stages=(Market.Stage(
                (Market.Situation("Рост", 1.0, (2.0, 1.0)),)
            ),),
            package_prices=(25, 200),
            min_limits=(0, 0),
            commissions=(0.0, 0.0)
        )
        init_state = State(holdings_prices=(100, 800), cash=600)
        tree = StatesTree(init_state, market)

        self.assertEqual(tree.root.expected_wealth, 3000)
        best = tree.root.best_manage.state
        self.assertEqual(best.holdings_prices, (1500, 0))
        self.assertEqual(best.cash, 0)

    def test_full_brute_force_small(self):
        """
        1 этап, 2 равновероятные ситуации: (2.0, 0.5) и (0.5, 2.0).
        Начальные: x1=100, x2=100, c=100. Пакеты (100, 100).
        Аналитически: максимум достигается при c=0, ожидаемый доход = 375.
        """
        market = Market(
            stages=(Market.Stage(
                (Market.Situation("Рост1", 0.5, (2.0, 0.5)),
                 Market.Situation("Рост2", 0.5, (0.5, 2.0)))
            ),),
            package_prices=(100, 100),
            min_limits=(0, 0),
            commissions=(0.0, 0.0)
        )
        init_state = State(holdings_prices=(100, 100), cash=100)
        tree = StatesTree(init_state, market)

        self.assertEqual(tree.root.expected_wealth, 375)
        self.assertEqual(tree.root.best_manage.state.cash, 0)

    def test_zero_portfolio(self):
        """
        Нулевой портфель. Ожидается: доход 0, управление не меняет состояние.
        """
        market = Market(
            stages=(Market.Stage(
                (Market.Situation("Рост", 1.0, (1.5, 1.5)),)
            ),),
            package_prices=(100, 100),
            min_limits=(0, 0),
            commissions=(0.0, 0.0)
        )
        init_state = State(holdings_prices=(0, 0), cash=0)
        tree = StatesTree(init_state, market)

        self.assertEqual(tree.root.expected_wealth, 0)
        self.assertEqual(tree.root.best_manage.state, init_state)

    def test_zero_return(self):
        """
        Нулевая доходность и нулевая комиссия. Капитал не меняется (300).
        """
        market = Market(
            stages=(Market.Stage(
                (Market.Situation("Стагнация", 1.0, (1.0, 1.0)),)
            ),),
            package_prices=(100, 100),
            min_limits=(0, 0),
            commissions=(0.0, 0.0)
        )
        init_state = State(holdings_prices=(100, 100), cash=100)
        tree = StatesTree(init_state, market)

        self.assertEqual(tree.root.expected_wealth, 300)

    def test_invalid_data(self):
        """
        Некорректные данные: число факторов не совпадает с числом активов.
        """
        with self.assertRaises(ValueError):
            Market(
                stages=(Market.Stage(
                    (Market.Situation("Ошибка", 1.0, (1.1, 1.1, 1.1)),)
                ),),
                package_prices=(100, 100),
                min_limits=(0, 0),
                commissions=(0.0, 0.0)
            )

    def test_invalid_limits_length(self):
        """Некорректная длина min_limits."""
        with self.assertRaises(ValueError):
            Market(
                stages=(Market.Stage(
                    (Market.Situation("OK", 1.0, (1.0, 1.0)),)
                ),),
                package_prices=(100, 100),
                min_limits=(0, 0, 0),  # 3 вместо 2
                commissions=(0.0, 0.0)
            )

    def test_invalid_commissions_length(self):
        """Некорректная длина commissions."""
        with self.assertRaises(ValueError):
            Market(
                stages=(Market.Stage(
                    (Market.Situation("OK", 1.0, (1.0, 1.0)),)
                ),),
                package_prices=(100, 100),
                min_limits=(0, 0),
                commissions=(0.0, 0.0, 0.0)  # 3 вместо 2
            )

    def test_sell_to_buy(self):
        """
        Продажа одного актива для покупки другого за один шаг.
        ЦБ1 не растет (1.0), ЦБ2 растет (2.0). Продаем ЦБ1, покупаем ЦБ2.
        """
        market = Market(
            stages=(Market.Stage(
                (Market.Situation("Рост ЦБ2", 1.0, (1.0, 2.0)),)
            ),),
            package_prices=(100, 100),
            min_limits=(0, 0),
            commissions=(0.0, 0.0)
        )
        init_state = State(holdings_prices=(100, 0), cash=0)
        tree = StatesTree(init_state, market)

        self.assertEqual(tree.root.expected_wealth, 200)
        best = tree.root.best_manage.state
        self.assertEqual(best.holdings_prices, (0, 100))
        self.assertEqual(best.cash, 0)

    def test_no_loan_constraint(self):
        """
        Запрет кредита: без продажи нельзя купить актив.
        ЦБ1 растет (1.5), ЦБ2 падает (1.0). Оставляем ЦБ1, итог = 150.
        """
        market = Market(
            stages=(Market.Stage(
                (Market.Situation("Рост", 1.0, (1.5, 1.0)),)
            ),),
            package_prices=(100, 100),
            min_limits=(0, 0),
            commissions=(0.0, 0.0)
        )
        init_state = State(holdings_prices=(100, 0), cash=0)
        tree = StatesTree(init_state, market)

        self.assertEqual(tree.root.expected_wealth, 150)
        best = tree.root.best_manage.state
        self.assertEqual(best.holdings_prices, (100, 0))
        self.assertEqual(best.cash, 0)

    # --- ТЕСТЫ НА КОМИССИИ ---

    def test_buy_with_commission(self):
        """
        Покупка с комиссией.
        Кэш: 110. Пакет ЦБ1: 100. Комиссия на ЦБ1: 10%.
        Стоимость покупки: 100 + 10% = 110. Кэш уходит в 0. ЦБ1 = 100.
        """
        market = Market(
            stages=(Market.Stage(
                (Market.Situation("Ноль", 1.0, (1.2, 1.0)),)
            ),),
            package_prices=(100, 100),
            min_limits=(0, 0),
            commissions=(0.10, 0.0)
        )
        init_state = State(holdings_prices=(0, 0), cash=110)
        tree = StatesTree(init_state, market)

        best = tree.root.best_manage.state
        self.assertEqual(best.holdings_prices, (100, 0))
        self.assertEqual(best.cash, 0)
        self.assertEqual(tree.root.expected_wealth, 120)

    def test_cannot_buy_with_commission(self):
        """
        Недостаточно кэша на покупку с комиссией.
        Кэш: 100. Пакет: 100. Комиссия 10%. Нужно 110. Купить нельзя.
        """
        market = Market(
            stages=(Market.Stage(
                (Market.Situation("Ноль", 1.0, (1.0, 1.0)),)
            ),),
            package_prices=(100, 100),
            min_limits=(0, 0),
            commissions=(0.10, 0.0)
        )
        init_state = State(holdings_prices=(0, 0), cash=100)
        tree = StatesTree(init_state, market)

        best = tree.root.best_manage.state
        self.assertEqual(best.holdings_prices, (0, 0))
        self.assertEqual(best.cash, 100)
        self.assertEqual(tree.root.expected_wealth, 100)

    def test_sell_with_commission(self):
        """
        Продажа с комиссией.
        ЦБ1: 100 (номинал), кэш 0. Комиссия 10%. ЦБ1 падает (0.5).
        Держать: 100 * 0.5 = 50. Продать: 100 * (1 - 0.1) = 90.
        Ожидается: продать, кэш = 90.
        """
        market = Market(
            stages=(Market.Stage(
                (Market.Situation("Падение", 1.0, (0.5, 1.0)),)
            ),),
            package_prices=(100, 100),
            min_limits=(0, 0),
            commissions=(0.10, 0.0)
        )
        init_state = State(holdings_prices=(100, 0), cash=0)
        tree = StatesTree(init_state, market)

        best = tree.root.best_manage.state
        self.assertEqual(best.holdings_prices, (0, 0))
        self.assertEqual(best.cash, 90)
        self.assertEqual(tree.root.expected_wealth, 90)

    def test_no_reason_to_sell_with_commission(self):
        """
        Продажа с комиссией невыгодна.
        ЦБ1 растет (1.5). Держать: 150. Продать: 90 (из-за комиссии).
        Ожидается: оставить ЦБ1.
        """
        market = Market(
            stages=(Market.Stage(
                (Market.Situation("Рост", 1.0, (1.5, 1.0)),)
            ),),
            package_prices=(100, 100),
            min_limits=(0, 0),
            commissions=(0.10, 0.0)
        )
        init_state = State(holdings_prices=(100, 0), cash=0)
        tree = StatesTree(init_state, market)

        best = tree.root.best_manage.state
        self.assertEqual(best.holdings_prices, (100, 0))
        self.assertEqual(best.cash, 0)
        self.assertEqual(tree.root.expected_wealth, 150)

    # --- ТЕСТЫ НА МИНИМАЛЬНЫЕ ЛИМИТЫ ---

    def test_min_limit_blocks_sell(self):
        """
        Нельзя продать ниже минимального лимита.
        ЦБ1: 50. Лимит: 50. Пакет: 50. Продать 1 пакет нельзя (останется 0 < 50).
        ЦБ1 падает (0.5). Ожидается: оставить, итог = 25.
        """
        market = Market(
            stages=(Market.Stage(
                (Market.Situation("Падение", 1.0, (0.5, 1.0)),)
            ),),
            package_prices=(50, 100),
            min_limits=(50, 0),
            commissions=(0.0, 0.0)
        )
        init_state = State(holdings_prices=(50, 0), cash=0)
        tree = StatesTree(init_state, market)

        best = tree.root.best_manage.state
        self.assertEqual(best.holdings_prices, (50, 0))
        self.assertEqual(best.cash, 0)

    def test_min_limit_allows_buy(self):
        """
        Минимальный лимит не мешает покупке.
        ЦБ1: 100, Лимит: 50. Кэш: 100. Пакет: 50. ЦБ1 растет (2.0).
        Ожидается: купить 2 пакета (100 кэша), ЦБ1 = 200.
        """
        market = Market(
            stages=(Market.Stage(
                (Market.Situation("Рост", 1.0, (2.0, 1.0)),)
            ),),
            package_prices=(50, 100),
            min_limits=(50, 0),
            commissions=(0.0, 0.0)
        )
        init_state = State(holdings_prices=(100, 0), cash=100)
        tree = StatesTree(init_state, market)

        best = tree.root.best_manage.state
        self.assertEqual(best.holdings_prices, (200, 0))
        self.assertEqual(best.cash, 0)
        self.assertEqual(tree.root.expected_wealth, 400)


if __name__ == '__main__':
    unittest.main()