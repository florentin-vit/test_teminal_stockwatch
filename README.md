# stockwatch

A small command-line tool that downloads historical stock prices, calculates annualised return and volatility, compares correlations, and simulates random long-only portfolios.

## requirements

- Python 3.10 or newer
- internet connection for Yahoo Finance data

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## usage

Run the program with one or more ticker symbols:

```bash
python stockwatch.py AAPL MSFT KO
```

Optional arguments:

```bash
python stockwatch.py AAPL MSFT --start 2020-01-01 --end 2025-01-01
python stockwatch.py AAPL MSFT --interval 1wk
python stockwatch.py AAPL MSFT --interval 1mo
```

- `--start`: first requested date (`YYYY-MM-DD`). Defaults to five years ago.
- `--end`: end date (`YYYY-MM-DD`). Defaults to tomorrow; Yahoo Finance treats this as an exclusive end date.
- `--interval`: `1d`, `1wk`, or `1mo`. Defaults to daily data.

The program removes duplicate ticker symbols and reports symbols for which no data was found. It prints the first and last dates remaining after incomplete rows are removed. **Important:** portfolio calculations currently use dates where every selected valid ticker has a price. If tickers have different listing dates, earlier history for the older ticker is excluded from the shared dataset. For example, combining AAPL with ABNB means the common range starts around ABNB's first available trading data, not in 2015.

The chart is saved as `portfolio_optimization.png` in the current directory.

## functions

The main functions in `stockwatch.py` are grouped by task:

- `get_parser()` and `clean_tickers()` handle command-line input.
- `check_dates()` validates the requested date range.
- `download_prices()` downloads and cleans price data.
- `calculate_returns()`, `calculate_statistics()`, and `calculate_correlation()` calculate historical metrics.
- `simulate_portfolios()` generates random long-only portfolios.
- `find_best_portfolios()` selects the minimum-volatility and maximum-Sharpe portfolios.
- `print_statistics()`, `print_best_portfolios()`, and `plot_portfolios()` display the results.
- `main()` connects the workflow.

## tests

Run the unit tests with:

```bash
python -m unittest -v
```

The tests use mocked price data, so they do not need a live Yahoo Finance request.
