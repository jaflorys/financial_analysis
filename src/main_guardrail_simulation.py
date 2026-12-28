import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# CONFIGURATION
# ============================================================

DATA_URL = "https://pages.stern.nyu.edu/adamodar/" "pc/datasets/histretSP.xlsx"

START_YEAR = 1928
END_YEAR = 2025

N_SIMULATIONS = 10_000
N_YEARS = 40
SEED = 42

INITIAL_PORTFOLIO = 2.7e6
INITIAL_WITHDRAWAL_RATE = 0.037
INITIAL_SPENDING = INITIAL_PORTFOLIO * INITIAL_WITHDRAWAL_RATE

# Two-sided guardrails
LOWER_RATE_MULTIPLIER = 0.80
UPPER_RATE_MULTIPLIER = 1.20
SPENDING_INCREASE = 0.10
SPENDING_DECREASE = 0.10

# Optional spending constraints, in today's dollars.
# Set to None to disable.
SPENDING_FLOOR = 56000
SPENDING_CEILING = None

ALLOCATIONS = {
    "60/40": 0.60,
    "70/30": 0.70,
    "75/25": 0.75,
}


# ============================================================
# HISTORICAL DATA
# ============================================================


def load_historical_returns():
    raw = pd.read_excel(DATA_URL, sheet_name=1, header=None, skiprows=20)
    raw.to_csv("historical_returns.csv", index=False, header=True)
    # Locate the year rows.
    year = pd.to_numeric(raw.iloc[:, 0], errors="coerce")
    mask = year.between(START_YEAR, END_YEAR)

    # Damodaran historical returns workbook layout.
    # Check these positions if the source changes.
    columns = {
        "Stocks": 1,
        "Bonds": 4,
        "Inflation": 20,
    }

    data = pd.DataFrame({"Year": year.loc[mask].to_numpy()})

    for name, column in columns.items():
        data[name] = pd.to_numeric(raw.loc[mask, column], errors="coerce").to_numpy()

    data = data.dropna()
    data["Year"] = data["Year"].astype(int)
    data = data.sort_values("Year").set_index("Year")

    expected = np.arange(START_YEAR, END_YEAR + 1)
    if not np.array_equal(data.index.to_numpy(), expected):
        raise ValueError(
            "Historical years missing or duplicated. "
            "Check the source workbook layout."
        )

    if (data[["Stocks", "Bonds", "Inflation"]] <= -1).any().any():
        raise ValueError("Invalid historical return or inflation.")

    real = pd.DataFrame(index=data.index)

    for asset in ["Stocks", "Bonds"]:
        real[asset] = ((1 + data[asset]) / (1 + data["Inflation"])) - 1

    return real


def calibrate(real):
    mu = real[["Stocks", "Bonds"]].mean().to_numpy()
    cov = real[["Stocks", "Bonds"]].cov().to_numpy()
    sigma = real[["Stocks", "Bonds"]].std().to_numpy()
    rho = real["Stocks"].corr(real["Bonds"])

    print("\nHISTORICAL REAL-RETURN CALIBRATION")
    print(f"Years: {real.index.min()}-{real.index.max()}")
    print(f"Observations: {len(real)}")
    print(f"Stock mean:       {mu[0]:.2%}")
    print(f"Bond mean:        {mu[1]:.2%}")
    print(f"Stock volatility: {sigma[0]:.2%}")
    print(f"Bond volatility:  {sigma[1]:.2%}")
    print(f"Stock/bond correlation: {rho:.3f}")
    print("Covariance matrix:\n", cov)

    return mu, cov


# ============================================================
# RETURN GENERATION
# ============================================================


def generate_returns(real, mu, cov):
    rng_normal = np.random.default_rng(SEED)
    rng_bootstrap = np.random.default_rng(SEED + 1)

    # Correlated normal returns.
    normal = rng_normal.multivariate_normal(
        mean=mu, cov=cov, size=(N_SIMULATIONS, N_YEARS)
    )

    # Paired bootstrap: same historical year for both assets.
    historical_pairs = real[["Stocks", "Bonds"]].to_numpy()

    indices = rng_bootstrap.integers(
        0, len(historical_pairs), size=(N_SIMULATIONS, N_YEARS)
    )

    bootstrap = historical_pairs[indices]

    return {
        "Normal": normal,
        "Bootstrap": bootstrap,
    }


# ============================================================
# RETIREMENT SIMULATION
# ============================================================


def simulate_retirement(asset_returns, stock_weight, use_guardrails=True):
    """
    All balances and spending are in constant real dollars.

    Sequence each year:
      1. Observe beginning-of-year portfolio.
      2. Apply guardrails to planned real spending.
      3. Withdraw available funds.
      4. Rebalance remaining portfolio.
      5. Apply annual real portfolio return.

    A spending failure occurs when the portfolio cannot
    fund the planned withdrawal, even if a floor is active.
    """

    n_paths, n_years, n_assets = asset_returns.shape
    assert n_assets == 2

    balances = np.zeros((n_paths, n_years + 1))
    planned_spending = np.zeros((n_paths, n_years))
    actual_spending = np.zeros((n_paths, n_years))
    withdrawal_rates = np.zeros((n_paths, n_years))

    cut_events = np.zeros((n_paths, n_years), dtype=bool)
    raise_events = np.zeros((n_paths, n_years), dtype=bool)
    shortfalls = np.zeros((n_paths, n_years), dtype=bool)

    portfolio = np.full(n_paths, INITIAL_PORTFOLIO)
    spending = np.full(n_paths, INITIAL_SPENDING)

    balances[:, 0] = portfolio

    lower_rate = INITIAL_WITHDRAWAL_RATE * LOWER_RATE_MULTIPLIER
    upper_rate = INITIAL_WITHDRAWAL_RATE * UPPER_RATE_MULTIPLIER

    for year in range(n_years):

        if use_guardrails and year > 0:

            # Current proposed withdrawal rate before adjustment.
            proposed_rate = np.divide(
                spending, portfolio, out=np.full(n_paths, np.inf), where=portfolio > 0
            )

            # Apply at most one 10% adjustment per year.
            cut = proposed_rate > upper_rate
            increase = (proposed_rate < lower_rate) & (portfolio > 0)

            spending = np.where(cut, spending * (1 - SPENDING_DECREASE), spending)

            spending = np.where(increase, spending * (1 + SPENDING_INCREASE), spending)

            cut_events[:, year] = cut
            raise_events[:, year] = increase

        if not use_guardrails:
            spending[:] = INITIAL_SPENDING

        # Apply optional real-dollar spending limits.
        if SPENDING_FLOOR is not None:
            spending = np.maximum(spending, SPENDING_FLOOR)

        if SPENDING_CEILING is not None:
            spending = np.minimum(spending, SPENDING_CEILING)

        planned_spending[:, year] = spending

        withdrawal_rates[:, year] = np.divide(
            spending, portfolio, out=np.full(n_paths, np.inf), where=portfolio > 0
        )

        # Actual funded withdrawal cannot exceed assets.
        funded = np.minimum(spending, np.maximum(portfolio, 0))

        actual_spending[:, year] = funded

        shortfalls[:, year] = funded < spending - 1e-8

        remaining = np.maximum(portfolio - funded, 0)

        # Annual rebalanced portfolio return.
        stocks = asset_returns[:, year, 0]
        bonds = asset_returns[:, year, 1]

        portfolio_return = stock_weight * stocks + (1 - stock_weight) * bonds

        # Protect against impossible <-100% normal draws.
        gross_return = np.maximum(1 + portfolio_return, 0)

        portfolio = remaining * gross_return
        balances[:, year + 1] = portfolio

    success = ~shortfalls.any(axis=1)

    first_shortfall = np.where(success, 0, np.argmax(shortfalls, axis=1) + 1)

    return {
        "balances": balances,
        "planned_spending": planned_spending,
        "actual_spending": actual_spending,
        "withdrawal_rates": withdrawal_rates,
        "cuts": cut_events,
        "raises": raise_events,
        "shortfalls": shortfalls,
        "success": success,
        "first_shortfall": first_shortfall,
    }


# ============================================================
# METRICS
# ============================================================


def summarize_result(method, allocation, strategy, result):
    balances = result["balances"]
    spending = result["actual_spending"]

    return {
        "Model": method,
        "Allocation": allocation,
        "Strategy": strategy,
        "Success %": 100 * result["success"].mean(),
        "Median Final $": np.median(balances[:, -1]),
        "P10 Final $": np.percentile(balances[:, -1], 10),
        "Median Spend $": np.median(spending.mean(axis=1)),
        "P10 Min Spend $": np.percentile(spending.min(axis=1), 10),
        "Mean Cuts": result["cuts"].sum(axis=1).mean(),
        "Mean Raises": result["raises"].sum(axis=1).mean(),
        "Any Shortfall %": 100 * (result["shortfalls"].any(axis=1).mean()),
    }


# ============================================================
# VISUALIZATION
# ============================================================


def plot_results(results, model="Bootstrap"):
    years = np.arange(N_YEARS + 1)
    spend_years = np.arange(1, N_YEARS + 1)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    for allocation in ALLOCATIONS:
        for strategy, style in [("Fixed", "--"), ("Guardrails", "-")]:
            result = results[(model, allocation, strategy)]

            balances = result["balances"]
            spending = result["actual_spending"]

            median_balance = np.median(balances, axis=0)
            p10_balance = np.percentile(balances, 10, axis=0)
            p25_balance = np.percentile(balances, 25, axis=0)

            median_spending = np.median(spending, axis=0)
            p10_spending = np.percentile(spending, 10, axis=0)
            p_25_spending = np.percentile(spending, 25, axis=0)

            label = f"{allocation} {strategy}"

            axes[0, 0].plot(years, median_balance / 1e6, linestyle=style, label=label)

            axes[0, 1].plot(years, p10_balance / 1e6, linestyle=style, label=label)

            axes[0, 2].plot(years, p25_balance / 1e6, linestyle=style, label=label)

            axes[1, 0].plot(
                spend_years, median_spending / 1000, linestyle=style, label=label
            )

            axes[1, 1].plot(
                spend_years, p10_spending / 1000, linestyle=style, label=label
            )

            axes[1, 2].plot(
                spend_years, p_25_spending / 1000, linestyle=style, label=label
            )

    titles = [
        "Median Real Portfolio Balance",
        "10th Percentile Real Portfolio Balance",
        "25th Percentile Real Portfolio Balance",
        "Median Annual Real Spending",
        "10th Percentile Annual Real Spending",
        "25th Percentile Annual Real Spending",
    ]

    for ax, title in zip(axes.flat, titles):
        ax.set_title(title)
        ax.set_xlabel("Retirement Year")
        ax.grid(True)
        ax.legend(fontsize=8)

    axes[0, 0].set_ylabel("Millions of dollars")
    axes[0, 1].set_ylabel("Millions of dollars")
    axes[0, 2].set_ylabel("Millions of dollars")
    axes[1, 0].set_ylabel("Thousands of dollars")
    axes[1, 1].set_ylabel("Thousands of dollars")
    axes[1, 2].set_ylabel("Thousands of dollars")

    fig.suptitle(f"{model}: Fixed Spending vs Two-Sided Guardrails", fontsize=14)

    plt.tight_layout()
    plt.show()


# ============================================================
# MAIN
# ============================================================


def main():
    real = load_historical_returns()
    mu, cov = calibrate(real)
    return_models = generate_returns(real, mu, cov)

    results = {}
    summary_rows = []

    for model_name, simulated in return_models.items():

        for allocation, stock_weight in ALLOCATIONS.items():

            for strategy, use_guardrails in [("Fixed", False), ("Guardrails", True)]:
                result = simulate_retirement(
                    simulated, stock_weight, use_guardrails=use_guardrails
                )

                key = (model_name, allocation, strategy)
                results[key] = result

                summary_rows.append(
                    summarize_result(model_name, allocation, strategy, result)
                )

    summary = pd.DataFrame(summary_rows)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)

    print("\nRETIREMENT STRATEGY COMPARISON")
    print(summary.round(2).to_string(index=False))

    # Save results for further analysis.
    summary.to_csv("retirement_guardrails_summary.csv", index=False)
    plot_results(results, model="Bootstrap")
    plot_results(results, model="Normal")

    return results, summary


if __name__ == "__main__":
    results, summary = main()
