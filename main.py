import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

TICKER = "SPY"  # S&P 500 ETF (Total Return)
START_DATE = "1996-01-01"
END_DATE = "2026-01-01"
INITIAL_INVESTMENT = 1_000
MONTHLY_CONTRIBUTION = 1_000
INVESTMENT_HORIZON_YEARS = 40
MONTHS_PER_YEAR = 12
NUM_SIMULATIONS = 10_000
TARGET_GOAL = 5_000_000
RANDOM_SEED = 33
SAMPLE_PATHS_TO_PLOT = 100


def fetch_and_analyze_historical_data(
    ticker: str,
    start_date: str,
    end_date: str,
    months_per_year: int,
) -> tuple[float, float]:
    """Download historical prices and compute empirical return metrics."""
    market_df = yf.download(
        tickers=ticker,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False,
    )

    market_df.columns = market_df.columns.get_level_values(0)
    daily_close = market_df["Close"]
    monthly_close = daily_close.resample("ME").last()
    monthly_returns = monthly_close.pct_change().dropna()

    monthly_mean_returns = monthly_returns.mean()
    monthly_geo_mean_returns = (
        (1 + monthly_returns).prod() ** (1 / len(monthly_returns)) - 1
    )
    monthly_std_dev = monthly_returns.std(ddof=1)
    annual_arithmetic_return = monthly_mean_returns * months_per_year
    annual_cagr = (1 + monthly_geo_mean_returns) ** months_per_year - 1
    annual_volatility = monthly_std_dev * np.sqrt(months_per_year)

    print(f"--- Historical Market Analysis ({ticker}) ---")
    print(f"Annual Arithmetic Return: {annual_arithmetic_return:.2%}")
    print(f"Annual CAGR: {annual_cagr:.2%}")
    print(f"Annual Volatility: {annual_volatility:.2%}")
    print(f"Monthly Mean Returns: {monthly_mean_returns:.4%}")
    print(
        f"Monthly Geometric Mean Returns: {monthly_geo_mean_returns:.4%}"
    )
    print(f"Monthly Standard Deviation: {monthly_std_dev:.4%}")

    return float(monthly_mean_returns), float(monthly_std_dev)


def run_monte_carlo_simulation(
    initial_investment: float,
    monthly_contribution: float,
    years: int,
    months_per_year: int,
    monthly_mean_return: float,
    monthly_std_dev: float,
    num_simulations: int,
) -> pd.DataFrame:
    """Simulate portfolio paths using empirical normal return draws."""
    total_months = years * months_per_year

    all_simulations = []
    for _ in range(num_simulations):
        sim_monthly_returns = np.random.normal(
            loc=monthly_mean_return,
            scale=monthly_std_dev,
            size=total_months,
        )
        current_portfolio_value = initial_investment
        portfolio_history = [current_portfolio_value]
        for monthly_return in sim_monthly_returns:
            current_portfolio_value *= 1 + monthly_return
            current_portfolio_value += monthly_contribution
            portfolio_history.append(current_portfolio_value)
        all_simulations.append(portfolio_history)

    return pd.DataFrame(all_simulations).T


def analyze_simulation_results(
    simulations_df: pd.DataFrame,
    initial_investment: float,
    monthly_contribution: float,
    years: int,
    months_per_year: int,
    target_goal: float,
) -> tuple[float, float]:
    """Compute summary risk and return metrics and print results."""
    total_months = years * months_per_year
    final_portfolio_values = simulations_df.iloc[-1]

    total_invested = (
        initial_investment + monthly_contribution * total_months
    )
    mean_final_value = final_portfolio_values.mean()
    percentile_10 = np.percentile(final_portfolio_values, 10)
    median_final_value = np.median(final_portfolio_values)
    percentile_90 = np.percentile(final_portfolio_values, 90)
    max_final_value = final_portfolio_values.max()
    prob_reaching_target = (target_goal <= final_portfolio_values).mean()
    prob_of_loss = (final_portfolio_values < total_invested).mean()

    print("\n--- Monte Carlo Simulation Results ---")
    print(f"Total Invested: ${total_invested:,.2f}")
    print(f"Mean Final Portfolio Value: ${mean_final_value:,.2f}")
    print(f"10th Percentile Final Portfolio Value: ${percentile_10:,.2f}")
    print(f"Median Final Portfolio Value: ${median_final_value:,.2f}")
    print(f"90th Percentile Final Portfolio Value: ${percentile_90:,.2f}")
    print(f"Maximum Final Portfolio Value: ${max_final_value:,.2f}")
    print(
        f"Probability of Reaching Target Goal (${target_goal:,.2f}): "
        f"{prob_reaching_target:.2%}"
    )
    print(f"Probability of Loss: {prob_of_loss:.2%}")

    return float(total_invested), float(median_final_value)


def plot_simulation_results(
    simulations_df: pd.DataFrame,
    total_invested: float,
    median_final_value: float,
    target_goal: float,
    sample_paths: int,
) -> None:
    """Generate and save 300 DPI trajectory and distribution plots."""
    final_portfolio_values = simulations_df.iloc[-1]
    median_trajectory = simulations_df.median(axis=1)
    lower_bound = simulations_df.quantile(0.1, axis=1)
    upper_bound = simulations_df.quantile(0.9, axis=1)
    y_upper_limit = np.percentile(final_portfolio_values, 95) * 1.1

    plt.figure(figsize=(10, 6))
    plt.plot(
        simulations_df.iloc[:, :sample_paths],
        color="gray",
        alpha=0.12,
        linewidth=0.8,
    )
    plt.plot(
        median_trajectory,
        color="black",
        label="Median Trajectory",
        linewidth=2.5,
    )
    plt.plot(
        lower_bound,
        linestyle="--",
        color="red",
        label="10th Percentile Trajectory",
    )
    plt.plot(
        upper_bound,
        linestyle="--",
        color="green",
        label="90th Percentile Trajectory",
    )
    plt.axhline(
        y=target_goal,
        color="blue",
        linestyle=":",
        label="Target Goal",
    )
    plt.ylim(0, y_upper_limit)
    plt.gca().yaxis.set_major_formatter("${x:,.0f}")
    plt.title("Monte Carlo Simulation of Portfolio Performance (SPY)")
    plt.xlabel("Months")
    plt.ylabel("Portfolio Value")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("monte_carlo_trajectories.png", dpi=300)

    x_upper_limit = np.percentile(final_portfolio_values, 95)
    hist_bins = np.linspace(0, x_upper_limit, 50)

    plt.figure(figsize=(10, 6))
    plt.hist(
        final_portfolio_values,
        bins=hist_bins,
        alpha=0.75,
        edgecolor="black",
    )
    plt.axvline(
        x=total_invested,
        color="red",
        linestyle="--",
        label="Total Invested Capital",
    )
    plt.axvline(
        x=median_final_value,
        color="black",
        linestyle="-",
        label="Median Final Value",
    )
    plt.axvline(
        x=target_goal,
        color="green",
        linestyle=":",
        label="Target Goal",
    )
    plt.xlim(0, x_upper_limit)
    plt.gca().xaxis.set_major_formatter("${x:,.0f}")
    plt.title(
        "Distribution of Final Portfolio Values (Up to 95th Percentile)"
    )
    plt.xlabel("Final Portfolio Value")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    plt.savefig("final_portfolio_distribution.png", dpi=300)
    plt.show()


def main() -> None:
    """Execute the full empirical Monte Carlo simulation workflow."""
    np.random.seed(RANDOM_SEED)

    monthly_mean, monthly_std = fetch_and_analyze_historical_data(
        ticker=TICKER,
        start_date=START_DATE,
        end_date=END_DATE,
        months_per_year=MONTHS_PER_YEAR,
    )
    simulations_df = run_monte_carlo_simulation(
        initial_investment=INITIAL_INVESTMENT,
        monthly_contribution=MONTHLY_CONTRIBUTION,
        years=INVESTMENT_HORIZON_YEARS,
        months_per_year=MONTHS_PER_YEAR,
        monthly_mean_return=monthly_mean,
        monthly_std_dev=monthly_std,
        num_simulations=NUM_SIMULATIONS,
    )
    total_invested, median_value = analyze_simulation_results(
        simulations_df=simulations_df,
        initial_investment=INITIAL_INVESTMENT,
        monthly_contribution=MONTHLY_CONTRIBUTION,
        years=INVESTMENT_HORIZON_YEARS,
        months_per_year=MONTHS_PER_YEAR,
        target_goal=TARGET_GOAL,
    )
    plot_simulation_results(
        simulations_df=simulations_df,
        total_invested=total_invested,
        median_final_value=median_value,
        target_goal=TARGET_GOAL,
        sample_paths=SAMPLE_PATHS_TO_PLOT,
    )


if __name__ == "__main__":
    main()