import yfinance as yf
import numpy as npy
import pandas as pd
import argparse
import matplotlib.pyplot as plt
import datetime
import calendar
import sys


# 1. arguments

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

args = parser.parse_args()

if args.start >= args.end:
    print("start date must be before end date.")
    sys.exit(1)

# 2. settings


# 2. settings

tickers = [ticker.upper() for ticker in args.tickers]
tickers = list(dict.fromkeys(tickers))

periods_per_year = {
    "1d": 252,
    "1wk": 52,
    "1mo": 12
}

periods = periods_per_year[args.interval]

risk_free_rate = 0.04
number_of_portfolios = 10000

rng = npy.random.default_rng(42)


# 3. download data

print("\ndownloading stock data...")

try:
    data = yf.download(
        tickers=" ".join(tickers),
        start=args.start,
        end=args.end,
        interval=args.interval,
        auto_adjust=True,
        progress=False,
        group_by="column"
    )

except Exception as error:
    print(f"\nerror downloading data: {error}")
    sys.exit(1)

if data.empty:
    print("\nno stock data found. check your tickers and dates.")
    sys.exit(1)

prices = data["Close"]

# yfinance can return a series instead of a dataframe for one ticker
if isinstance(prices, pd.Series):
    prices = prices.to_frame(name=tickers[0])

prices = prices.dropna(axis=1, how="all")

valid_tickers = [ticker for ticker in tickers if ticker in prices.columns]
invalid_tickers = [ticker for ticker in tickers if ticker not in prices.columns]

if invalid_tickers:
    print(f"\nno data found for: {', '.join(invalid_tickers)}")

if len(valid_tickers) == 0:
    print("\nno valid tickers found.")
    sys.exit(1)

prices = prices[valid_tickers]

# only keep dates where every selected stock has a price
prices = prices.dropna(axis=0, how="any")

if len(prices) < 3:
    print("\nnot enough common price data.")
    sys.exit(1)

print(f"\nsuccessfully downloaded: {', '.join(valid_tickers)}")
print(f"data points: {len(prices)}")


# 4. calculate returns

daily_returns = prices.pct_change(fill_method=None).dropna()

if len(daily_returns) < 2:
    print("\nnot enough return data.")
    sys.exit(1)


# 5. annualised statistics

# geometric return shows the compounded historical growth per year
annual_returns = (1 + daily_returns).prod() ** (periods / len(daily_returns)) - 1

# standard deviation measures how much returns vary
annual_volatility = daily_returns.std() * npy.sqrt(periods)

statistics = pd.DataFrame({
    "annual return": annual_returns,
    "annual volatility": annual_volatility
})

print("\nannualised statistics:")
print(statistics.to_string(
    formatters={
        "annual return": "{:.2%}".format,
        "annual volatility": "{:.2%}".format
    }
))


# 6. correlation matrix

correlation_matrix = daily_returns.corr()

print("\ncorrelation matrix:")
print(correlation_matrix.round(3))


# 7. prepare portfolio calculations

number_of_stocks = len(valid_tickers)

if number_of_stocks < 2:
    print("\nonly one valid ticker. skipping portfolio simulation.")
    sys.exit(0)

# expected returns and covariance are annualised
expected_returns = daily_returns.mean() * periods
covariance = daily_returns.cov() * periods

# convert the covariance dataframe into a numpy array
# this makes it easier to access individual values using two indexes
covariance_array = covariance.to_numpy()

portfolio_returns = []
portfolio_volatility = []
portfolio_sharpe = []
portfolio_weights = []


# 8. simulate random portfolios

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


# 9. find the best portfolios

# argmin gives the position of the smallest value in a list
min_volatility_index = npy.argmin(portfolio_volatility)

# argmax gives the position of the largest value in a list
max_sharpe_index = npy.argmax(portfolio_sharpe)

min_volatility_return = portfolio_returns[min_volatility_index]
min_volatility_vol = portfolio_volatility[min_volatility_index]
min_volatility_weights = portfolio_weights[min_volatility_index]

max_sharpe_return = portfolio_returns[max_sharpe_index]
max_sharpe_vol = portfolio_volatility[max_sharpe_index]
max_sharpe_weights = portfolio_weights[max_sharpe_index]


print("\nrisk free rate:", f"{risk_free_rate:.2%}")

print("\nminimum volatility portfolio:")
print("annual return:", f"{min_volatility_return:.2%}")
print("annual volatility:", f"{min_volatility_vol:.2%}")

for stock in range(number_of_stocks):
    print(f"{valid_tickers[stock]}: {min_volatility_weights[stock]:.2%}")


print("\nmaximum sharpe portfolio:")
print("annual return:", f"{max_sharpe_return:.2%}")
print("annual volatility:", f"{max_sharpe_vol:.2%}")
print("sharpe ratio:", f"{portfolio_sharpe[max_sharpe_index]:.3f}")

for stock in range(number_of_stocks):
    print(f"{valid_tickers[stock]}: {max_sharpe_weights[stock]:.2%}")


# 10. plot portfolios

plt.figure(figsize=(12, 7))

scatter = plt.scatter(
    portfolio_volatility,
    portfolio_returns,
    c=portfolio_sharpe,
    cmap="viridis",
    alpha=0.5
)

plt.colorbar(scatter, label="sharpe ratio")

plt.scatter(
    min_volatility_vol,
    min_volatility_return,
    color="red",
    marker="*",
    s=250,
    label="minimum volatility"
)

plt.scatter(
    max_sharpe_vol,
    max_sharpe_return,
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

plt.savefig("portfolio_optimization.png", dpi=300)
plt.close()

print("\nchart saved as portfolio_optimization.png")
