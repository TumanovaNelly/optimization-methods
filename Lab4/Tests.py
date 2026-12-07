import unittest
from Lab4.Program import Market, State, StatesTree


class TestStatesTree(unittest.TestCase):

    def test_manual_calculation_base(self):
        """
        1 этап, 1 ситуация (рост ЦБ1 в 2 раза, остальные без изменений).
        Ожидается: инвестор вкладывает все 1900 кэша в ЦБ1.
        Итоговый капитал: (100+800+400+600)*2 + 0 + 0 + 0 = 3800.
        """
        market = Market(
            stages=(Market.Stage(
                (Market.Situation("Рост", 1.0, (2.0, 1.0, 1.0)),)
            ),),
            package_prices=(25, 200, 100)
        )
        init_state = State(holdings_prices=(100, 800, 400), cash=600)
        tree = StatesTree(init_state, market)

        self.assertEqual(tree.root.expected_wealth, 3800)
        best = tree.root.best_manage.state
        self.assertEqual(best.holdings_prices, (1900, 0, 0))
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
            package_prices=(100, 100)
        )
        init_state = State(holdings_prices=(100, 100), cash=100)
        tree = StatesTree(init_state, market)

        self.assertEqual(tree.root.expected_wealth, 375)
        self.assertEqual(tree.root.best_manage.state.cash, 0)

    def test_zero_portfolio(self):
        """
        Нулевой портфель: все активы и кэш равны 0.
        Ожидается: доход 0, управление пустое (состояние не меняется).
        """
        market = Market(
            stages=(Market.Stage(
                (Market.Situation("Рост", 1.0, (1.5, 1.5)),)
            ),),
            package_prices=(100, 100)
        )
        init_state = State(holdings_prices=(0, 0), cash=0)
        tree = StatesTree(init_state, market)

        self.assertEqual(tree.root.expected_wealth, 0)
        self.assertEqual(tree.root.best_manage.state, init_state)

    def test_zero_return(self):
        """
        Нулевая доходность: все коэффициенты равны 1.0.
        Ожидается: капитал не меняется (100+100+100 = 300),
        так как комиссии за транзакции нет.
        """
        market = Market(
            stages=(Market.Stage(
                (Market.Situation("Стагнация", 1.0, (1.0, 1.0)),)
            ),),
            package_prices=(100, 100)
        )
        init_state = State(holdings_prices=(100, 100), cash=100)
        tree = StatesTree(init_state, market)

        self.assertEqual(tree.root.expected_wealth, 300)

    def test_invalid_data(self):
        """
        Некорректные данные: число факторов не совпадает с числом активов.
        Ожидается: ValueError при создании Market.
        """
        with self.assertRaises(ValueError):
            Market(
                stages=(Market.Stage(
                    (Market.Situation("Ошибка", 1.0, (1.1, 1.1, 1.1)),)
                ),),
                package_prices=(100, 100)
            )

    def test_sell_to_buy(self):
        """
        Проверка перекладывания средств: продажа одного актива для покупки другого.
        Начало: ЦБ1=100, ЦБ2=0, кэш=0. ЦБ1 не растет (1.0), ЦБ2 растет (2.0).
        Ожидается: продать ЦБ1, купить ЦБ2, итог = 200.
        """
        market = Market(
            stages=(Market.Stage(
                (Market.Situation("Рост ЦБ2", 1.0, (1.0, 2.0)),)
            ),),
            package_prices=(100, 100)
        )
        init_state = State(holdings_prices=(100, 0), cash=0)
        tree = StatesTree(init_state, market)

        self.assertEqual(tree.root.expected_wealth, 200)
        best = tree.root.best_manage.state
        self.assertEqual(best.holdings_prices, (0, 100))
        self.assertEqual(best.cash, 0)

    def test_no_loan_constraint(self):
        """
        Запрет на кредит: при нулевом кэше нельзя купить актив без продажи другого.
        Начало: ЦБ1=100, кэш=0. ЦБ1 растет (1.5), ЦБ2 падает (1.0).
        Ожидается: оставить ЦБ1, итог = 150 (нельзя взять кредит и купить ЦБ2).
        """
        market = Market(
            stages=(Market.Stage(
                (Market.Situation("Рост", 1.0, (1.5, 1.0)),)
            ),),
            package_prices=(100, 100)
        )
        init_state = State(holdings_prices=(100, 0), cash=0)
        tree = StatesTree(init_state, market)

        self.assertEqual(tree.root.expected_wealth, 150)
        best = tree.root.best_manage.state
        self.assertEqual(best.holdings_prices, (100, 0))
        self.assertEqual(best.cash, 0)


if __name__ == '__main__':
    unittest.main()