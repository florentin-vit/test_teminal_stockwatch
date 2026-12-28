try:
    import yfinance as yf
except ImportError:
    yf = None
import numpy as npy
import pandas as pd
import argparse
import matplotlib.pyplot as plt
import datetime
import calendar
import sys


# 1. prepare input

def get_parser():
    today = datetime.date.today()

    five_years_ago = today.replace(
        year=today.year - 5,
        day=min(today.day, calendar.monthrange(today.year - 5, today.month)[1])
    )

    parser = argparse.ArgumentParser(description="analyse stock data")

    parser.add_argument(
        "tickers",
        nargs="+",
        help="enter one or more US stock tickers"
    )

    parser.add_argument(
        "--start",
        type=datetime.date.fromisoformat,
        default=five_years_ago,
        help="start date in YYYY-MM-DD format"
    )

    parser.add_argument(
        "--end",
        type=datetime.date.fromisoformat,
        default=today + datetime.timedelta(days=1),
        help="end date in YYYY-MM-DD format"
    )

    parser.add_argument(
        "--interval",
        default="1d",
        choices=["1d", "1wk", "1mo"],
        help="data interval"
    )

    return parser


def clean_tickers(tickers):
    tickers = [ticker.upper() for ticker in tickers]
    return list(dict.fromkeys(tickers))


def check_dates(start, end):
    if start >= end:
        raise ValueError("start date must be before end date.")


# 2. download and clean data

def download_prices(tickers, start, end, interval):
    check_dates(start, end)

    if yf is None:
        raise RuntimeError("yfinance is not installed. run: pip install yfinance")

    try:
        data = yf.download(
            tickers=" ".join(tickers),
            start=start,
            end=end,
            interval=interval,
            auto_adjust=True,
            progress=False,
            group_by="column"
        )
    except Exception as error:
        raise RuntimeError(f"error downloading data: {error}") from error

    if data.empty:
        raise ValueError("no stock data found. check your tickers and dates.")

    if "Close" not in data.columns.get_level_values(0) if isinstance(data.columns, pd.MultiIndex) else "Close" not in data.columns:
        raise ValueError("downloaded data does not contain closing prices.")

    prices = data["Close"]

    # yfinance can return a series instead of a dataframe for one ticker
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=tickers[0])

    prices = prices.dropna(axis=1, how="all")

    valid_tickers = [ticker for ticker in tickers if ticker in prices.columns]
    invalid_tickers = [ticker for ticker in tickers if ticker not in prices.columns]

    if len(valid_tickers) == 0:
        raise ValueError("no valid tickers found.")

    prices = prices[valid_tickers]

    # only keep dates where every selected stock has a price
    prices = prices.dropna(axis=0, how="any")

    if len(prices) < 3:
        raise ValueError("not enough common price data.")

    return prices, valid_tickers, invalid_tickers


# 3. calculate returns and statistics

def get_periods_per_year(interval):
    periods_per_year = {
        "1d": 252,
        "1wk": 52,
        "1mo": 12
    }
    return periods_per_year[interval]


def calculate_returns(prices):
    returns = prices.pct_change(fill_method=None).dropna()

    if len(returns) < 2:
        raise ValueError("not enough return data.")

    return returns


def calculate_statistics(returns, periods):
    # geometric return shows the compounded historical growth per year
    annual_returns = (1 + returns).prod() ** (periods / len(returns)) - 1

    # standard deviation measures how much returns vary
    annual_volatility = returns.std() * npy.sqrt(periods)

    statistics = pd.DataFrame({
        "annual return": annual_returns,
        "annual volatility": annual_volatility
    })

    return statistics


def calculate_correlation(returns):
    return returns.corr()


# 4. simulate portfolios

def simulate_portfolios(returns, periods, number_of_portfolios=10000, risk_free_rate=0.04, seed=42):
    number_of_stocks = returns.shape[1]

    if number_of_stocks < 2:
        raise ValueError("at least two stocks are needed for portfolio simulation.")

    # expected returns and covariance are annualised
    expected_returns = returns.mean() * periods
    covariance = returns.cov() * periods
    covariance_array = covariance.to_numpy()

    portfolio_returns = []
    portfolio_volatility = []
    portfolio_sharpe = []
    portfolio_weights = []

    rng = npy.random.default_rng(seed)

    for portfolio in range(number_of_portfolios):
        # generate one random weight for each stock
        weights = rng.random(number_of_stocks)

        # make all weights add up to 1
        weights = weights / npy.sum(weights)

        # calculate portfolio return
        portfolio_return = 0

        for stock in range(number_of_stocks):
            portfolio_return += weights[stock] * expected_returns.iloc[stock]

        # calculate portfolio variance
        portfolio_variance = 0

        for stock_a in range(number_of_stocks):
            for stock_b in range(number_of_stocks):
                portfolio_variance += (
                    weights[stock_a]
                    * covariance_array[stock_a, stock_b]
                    * weights[stock_b]
                )

        # variance is in squared units, so take the square root to get volatility
        portfolio_vol = npy.sqrt(max(portfolio_variance, 0))

        # calculate sharpe ratio
        if portfolio_vol > 0:
            sharpe_ratio = (portfolio_return - risk_free_rate) / portfolio_vol
        else:
            sharpe_ratio = 0

        portfolio_returns.append(portfolio_return)
        portfolio_volatility.append(portfolio_vol)
        portfolio_sharpe.append(sharpe_ratio)
        portfolio_weights.append(weights)

    return {
        "returns": npy.array(portfolio_returns),
        "volatility": npy.array(portfolio_volatility),
        "sharpe": npy.array(portfolio_sharpe),
        "weights": npy.array(portfolio_weights)
    }


def find_best_portfolios(portfolios):
    # argmin gives the position of the smallest value in an array
    min_volatility_index = npy.argmin(portfolios["volatility"])

    # argmax gives the position of the largest value in an array
    max_sharpe_index = npy.argmax(portfolios["sharpe"])

    return {
        "min_volatility_index": min_volatility_index,
        "max_sharpe_index": max_sharpe_index
    }


# 5. print results and plot

def print_statistics(statistics, correlation):
    print("\nannualised statistics:")
    print(statistics.to_string(
        formatters={
            "annual return": "{:.2%}".format,
            "annual volatility": "{:.2%}".format
        }
    ))

    print("\ncorrelation matrix:")
    print(correlation.round(3))


def print_best_portfolios(portfolios, best, tickers, risk_free_rate):
    min_index = best["min_volatility_index"]
    max_index = best["max_sharpe_index"]

    print("\nrisk free rate:", f"{risk_free_rate:.2%}")

    print("\nminimum volatility portfolio:")
    print("annual return:", f"{portfolios['returns'][min_index]:.2%}")
    print("annual volatility:", f"{portfolios['volatility'][min_index]:.2%}")

    for stock in range(len(tickers)):
        print(f"{tickers[stock]}: {portfolios['weights'][min_index][stock]:.2%}")

    print("\nmaximum sharpe portfolio:")
    print("annual return:", f"{portfolios['returns'][max_index]:.2%}")
    print("annual volatility:", f"{portfolios['volatility'][max_index]:.2%}")
    print("sharpe ratio:", f"{portfolios['sharpe'][max_index]:.3f}")

    for stock in range(len(tickers)):
        print(f"{tickers[stock]}: {portfolios['weights'][max_index][stock]:.2%}")


def plot_portfolios(portfolios, best, filename="portfolio_optimization.png"):
    min_index = best["min_volatility_index"]
    max_index = best["max_sharpe_index"]

    plt.figure(figsize=(12, 7))

    scatter = plt.scatter(
        portfolios["volatility"],
        portfolios["returns"],
        c=portfolios["sharpe"],
        cmap="viridis",
        alpha=0.5
    )

    plt.colorbar(scatter, label="sharpe ratio")

    plt.scatter(
        portfolios["volatility"][min_index],
        portfolios["returns"][min_index],
        color="red",
        marker="*",
        s=250,
        label="minimum volatility"
    )

    plt.scatter(
        portfolios["volatility"][max_index],
        portfolios["returns"][max_index],
        color="orange",
        marker="*",
        s=250,
        label="maximum sharpe"
    )

    plt.title("random portfolio simulation")
    plt.xlabel("annual volatility")
    plt.ylabel("annual return")

    plt.gca().xaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, _: f"{x:.0%}")
    )

    plt.gca().yaxis.set_major_formatter(
        plt.FuncFormatter(lambda y, _: f"{y:.0%}")
    )

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(filename, dpi=300)
    plt.close()


# 6. run everything

def main():
    parser = get_parser()
    args = parser.parse_args()

    tickers = clean_tickers(args.tickers)

    periods = get_periods_per_year(args.interval)
    risk_free_rate = 0.04
    number_of_portfolios = 10000

    print("\ndownloading stock data...")

    try:
        prices, valid_tickers, invalid_tickers = download_prices(
            tickers, args.start, args.end, args.interval
        )
    except (ValueError, RuntimeError) as error:
        print(f"\n{error}")
        sys.exit(1)

    if invalid_tickers:
        print(f"\nno data found for: {', '.join(invalid_tickers)}")

    print(f"\nsuccessfully downloaded: {', '.join(valid_tickers)}")
    print(f"date range: {prices.index[0].date()} to {prices.index[-1].date()}")
    print(f"data points: {len(prices)}")

    try:
        returns = calculate_returns(prices)
    except ValueError as error:
        print(f"\n{error}")
        sys.exit(1)

    statistics = calculate_statistics(returns, periods)
    correlation = calculate_correlation(returns)

    print_statistics(statistics, correlation)

    if len(valid_tickers) < 2:
        print("\nonly one valid ticker. skipping portfolio simulation.")
        return

    portfolios = simulate_portfolios(
        returns,
        periods,
        number_of_portfolios,
        risk_free_rate
    )

    best = find_best_portfolios(portfolios)

    print_best_portfolios(portfolios, best, valid_tickers, risk_free_rate)

    plot_portfolios(portfolios, best)
    print("\nchart saved as portfolio_optimization.png")


if __name__ == "__main__":
    main()
