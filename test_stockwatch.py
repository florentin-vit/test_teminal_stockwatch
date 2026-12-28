import datetime
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as npy
import pandas as pd

import stockwatch


class TestStockwatch(unittest.TestCase):

    def test_duplicate_tickers_are_removed(self):
        self.assertEqual(
            stockwatch.clean_tickers(["AAPL", "AAPL", "msft"]),
            ["AAPL", "MSFT"]
        )

    def test_reversed_dates_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "start date must be before end date"):
            stockwatch.check_dates(
                datetime.date(2026, 1, 1),
                datetime.date(2025, 1, 1)
            )

    def test_invalid_ticker_is_reported_without_removing_valid_data(self):
        dates = pd.date_range("2024-01-01", periods=4)
        columns = pd.MultiIndex.from_product([["Close"], ["AAPL", "NOTREAL"]])
        data = pd.DataFrame(
            [[100, npy.nan], [101, npy.nan], [102, npy.nan], [103, npy.nan]],
            index=dates,
            columns=columns
        )
        fake_yfinance = SimpleNamespace(download=lambda **kwargs: data)

        with patch.object(stockwatch, "yf", fake_yfinance):
            prices, valid, invalid = stockwatch.download_prices(
                ["AAPL", "NOTREAL"],
                datetime.date(2024, 1, 1),
                datetime.date(2025, 1, 1),
                "1d"
            )

        self.assertEqual(valid, ["AAPL"])
        self.assertEqual(invalid, ["NOTREAL"])
        self.assertEqual(list(prices.columns), ["AAPL"])

    def test_monthly_interval_uses_12_periods(self):
        self.assertEqual(stockwatch.get_periods_per_year("1mo"), 12)

    def test_portfolio_weights_are_valid_and_volatility_is_correct(self):
        returns = pd.DataFrame({
            "A": [0.01, 0.02, -0.01, 0.03],
            "B": [0.02, -0.01, 0.01, 0.02]
        })
        portfolios = stockwatch.simulate_portfolios(
            returns, periods=1, number_of_portfolios=10, seed=42
        )

        for weights in portfolios["weights"]:
            self.assertAlmostEqual(weights.sum(), 1.0, places=10)
            self.assertTrue((weights >= 0).all())

        weights = portfolios["weights"][0]
        covariance = returns.cov().to_numpy()
        expected_variance = 0
        for stock_a in range(2):
            for stock_b in range(2):
                expected_variance += (
                    weights[stock_a]
                    * covariance[stock_a, stock_b]
                    * weights[stock_b]
                )

        self.assertAlmostEqual(
            portfolios["volatility"][0],
            npy.sqrt(expected_variance),
            places=12
        )


if __name__ == "__main__":
    unittest.main()
