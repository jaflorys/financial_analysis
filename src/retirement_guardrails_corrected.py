"""Retirement guardrails: simulation, optimization, and validation.
Requires numpy, pandas, matplotlib, openpyxl.
"""

import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_URL = "https://pages.stern.nyu.edu/adamodar/pc/datasets/histretSP.xlsx"
START_YEAR, END_YEAR = 1928, 2025
N_SIMULATIONS, N_YEARS, SEED = 10_000, 40, 42
INITIAL_PORTFOLIO = 2.7e6
INITIAL_WITHDRAWAL_RATE = 0.037
INITIAL_SPENDING = INITIAL_PORTFOLIO * INITIAL_WITHDRAWAL_RATE
LOWER_RATE_MULTIPLIER, UPPER_RATE_MULTIPLIER = 0.80, 1.20
SPENDING_INCREASE, SPENDING_DECREASE = 0.10, 0.10
SPENDING_FLOOR, SPENDING_CEILING = 60_000, None
ALLOCATIONS = {"60/40": 0.60, "70/30": 0.70, "75/25": 0.75}
GRID = {
    "lower": [0.65, 0.70, 0.75, 0.80, 0.85],
    "upper": [1.10, 1.15, 1.20, 1.25, 1.30],
    "cut": [0.05, 0.08, 0.10, 0.12, 0.15],
    "raise": [0.03, 0.05, 0.07, 0.10],
}
MIN_SUCCESS = 0.95
MIN_SPEND = 60_000
MIN_SPEND_RELIABILITY = 0.90
MAX_DRAWDOWN = 0.30
MAX_DRAWDOWN_PROBABILITY = 0.5


def load_historical_returns():
    raw = pd.read_excel(DATA_URL, sheet_name=1, header=None, skiprows=20)
    years = pd.to_numeric(raw.iloc[:, 0], errors="coerce")
    mask = years.between(START_YEAR, END_YEAR)
    columns = {"Stocks": 1, "Bonds": 4, "Inflation": 20}
    data = pd.DataFrame({"Year": years.loc[mask].to_numpy()})
    for name, col in columns.items():
        data[name] = pd.to_numeric(raw.loc[mask, col], errors="coerce").to_numpy()
    if data.isna().any().any():
        raise ValueError("Missing historical return data; check workbook layout")
    data["Year"] = data["Year"].astype(int)
    data = data.sort_values("Year").set_index("Year")
    if not np.array_equal(data.index.to_numpy(), np.arange(START_YEAR, END_YEAR + 1)):
        raise ValueError("Missing/duplicated years; check workbook layout")
    if not np.isfinite(data.to_numpy()).all() or (data <= -1).any().any():
        raise ValueError("Invalid returns or inflation; verify decimal units")
    real = pd.DataFrame(index=data.index)
    for asset in ("Stocks", "Bonds"):
        real[asset] = (1 + data[asset]) / (1 + data["Inflation"]) - 1
    return real


def calibrate(real):
    pair = real[["Stocks", "Bonds"]]
    mu, cov = pair.mean().to_numpy(), pair.cov().to_numpy()
    print("Historical real returns:", len(pair), "years")
    print("Means:", mu, "Covariance:\n", cov)
    return mu, cov


def moving_block_bootstrap(real, block_size, seed, n_paths=N_SIMULATIONS):
    historical = real[["Stocks", "Bonds"]].to_numpy()
    n = len(historical)
    if not 1 <= block_size <= n:
        raise ValueError("Invalid block size")
    rng = np.random.default_rng(seed)
    n_blocks = (N_YEARS + block_size - 1) // block_size
    starts = rng.integers(0, n - block_size + 1, size=(n_paths, n_blocks))
    indices = (starts[:, :, None] + np.arange(block_size)).reshape(n_paths, -1)[
        :, :N_YEARS
    ]
    return historical[indices]


def generate_returns(real, mu, cov, n_paths=N_SIMULATIONS, seed=SEED):
    rng = np.random.default_rng(seed)
    # Reject impossible normal asset returns, rather than silently clipping them.
    normal = rng.multivariate_normal(mu, cov, size=(n_paths, N_YEARS))
    invalid = (~np.isfinite(normal).all(axis=2)) | (normal <= -1).any(axis=2)
    attempts = 0
    while invalid.any():
        attempts += 1
        if attempts > 100:
            raise RuntimeError("Could not generate valid normal return draws")
        normal[invalid] = rng.multivariate_normal(mu, cov, size=int(invalid.sum()))
        invalid = (~np.isfinite(normal).all(axis=2)) | (normal <= -1).any(axis=2)
    historical = real[["Stocks", "Bonds"]].to_numpy()
    indices = np.random.default_rng(seed + 1).integers(
        0, len(historical), size=(n_paths, N_YEARS)
    )
    return {
        "Normal": normal,
        "Bootstrap": historical[indices],
        "Block-3": moving_block_bootstrap(real, 3, seed + 3, n_paths),
        "Block-5": moving_block_bootstrap(real, 5, seed + 5, n_paths),
        "Block-10": moving_block_bootstrap(real, 10, seed + 10, n_paths),
    }


def simulate_retirement(
    asset_returns,
    stock_weight,
    use_guardrails=True,
    lower_multiplier=LOWER_RATE_MULTIPLIER,
    upper_multiplier=UPPER_RATE_MULTIPLIER,
    spending_increase=SPENDING_INCREASE,
    spending_decrease=SPENDING_DECREASE,
):
    if asset_returns.ndim != 3 or asset_returns.shape[2] != 2:
        raise ValueError("Expected (paths, years, 2) returns")
    if not 0 <= stock_weight <= 1 or not 0 < lower_multiplier < upper_multiplier:
        raise ValueError("Invalid allocation or guardrail multipliers")
    if not (0 <= spending_increase < 1 and 0 <= spending_decrease < 1):
        raise ValueError("Invalid spending adjustments")
    if (
        SPENDING_FLOOR is not None
        and SPENDING_CEILING is not None
        and SPENDING_FLOOR > SPENDING_CEILING
    ):
        raise ValueError("Floor exceeds ceiling")
    if not np.isfinite(asset_returns).all() or (asset_returns <= -1).any():
        raise ValueError("Invalid asset returns (<= -100% or non-finite)")
    n, t, _ = asset_returns.shape
    balances = np.zeros((n, t + 1))
    planned = np.zeros((n, t))
    actual = np.zeros((n, t))
    rates = np.zeros((n, t))
    cuts = np.zeros((n, t), bool)
    raises = np.zeros((n, t), bool)
    cut_triggers = np.zeros((n, t), bool)
    raise_triggers = np.zeros((n, t), bool)
    shortfalls = np.zeros((n, t), bool)
    portfolio = np.full(n, INITIAL_PORTFOLIO, dtype=float)

    def limit_spending(x):
        if SPENDING_FLOOR is not None:
            x = np.maximum(x, SPENDING_FLOOR)
        if SPENDING_CEILING is not None:
            x = np.minimum(x, SPENDING_CEILING)
        return x

    spending = limit_spending(np.full(n, INITIAL_SPENDING, dtype=float))
    balances[:, 0] = portfolio
    for year in range(t):
        if use_guardrails and year > 0:
            previous = spending.copy()
            proposed = np.divide(
                spending, portfolio, out=np.full(n, np.inf), where=portfolio > 0
            )
            cut = proposed > INITIAL_WITHDRAWAL_RATE * upper_multiplier
            raise_ = (proposed < INITIAL_WITHDRAWAL_RATE * lower_multiplier) & (
                portfolio > 0
            )
            cut_triggers[:, year] = cut
            raise_triggers[:, year] = raise_
            adjusted = np.where(cut, spending * (1 - spending_decrease), spending)
            adjusted = np.where(raise_, adjusted * (1 + spending_increase), adjusted)
            spending = limit_spending(adjusted)
            cuts[:, year] = (
                cut & (spending < previous) & ~np.isclose(spending, previous)
            )
            raises[:, year] = (
                raise_ & (spending > previous) & ~np.isclose(spending, previous)
            )
        elif not use_guardrails:
            spending = limit_spending(np.full(n, INITIAL_SPENDING))
        planned[:, year] = spending
        rates[:, year] = np.divide(
            spending, portfolio, out=np.full(n, np.inf), where=portfolio > 0
        )
        funded = np.minimum(spending, np.maximum(portfolio, 0))
        actual[:, year] = funded
        shortfalls[:, year] = funded < spending - 1e-8
        portfolio_return = (
            stock_weight * asset_returns[:, year, 0]
            + (1 - stock_weight) * asset_returns[:, year, 1]
        )
        gross = 1 + portfolio_return
        if (gross < 0).any() or not np.isfinite(gross).all():
            raise ValueError("Invalid portfolio gross return")
        portfolio = np.maximum(portfolio - funded, 0) * gross
        balances[:, year + 1] = portfolio
    success = ~shortfalls.any(axis=1)
    return {
        "balances": balances,
        "planned_spending": planned,
        "actual_spending": actual,
        "withdrawal_rates": rates,
        "cuts": cuts,
        "raises": raises,
        "cut_triggers": cut_triggers,
        "raise_triggers": raise_triggers,
        "shortfalls": shortfalls,
        "success": success,
        "first_shortfall": np.where(success, 0, np.argmax(shortfalls, axis=1) + 1),
    }


def optimization_metrics(result):
    actual = result["actual_spending"]
    planned = result["planned_spending"]
    peaks = np.maximum.accumulate(actual, axis=1)
    drawdowns = np.divide(
        peaks - actual, peaks, out=np.zeros_like(actual), where=peaks > 0
    )
    path_avg = actual.mean(axis=1)
    return {
        "Success": float(result["success"].mean()),
        "Mean Spend": float(path_avg.mean()),
        "P10 Mean Spend": float(np.percentile(path_avg, 10)),
        "Spending Reliability": float((actual.min(axis=1) >= MIN_SPEND).mean()),
        "Severe Drawdown Probability": float(
            (drawdowns.max(axis=1) > MAX_DRAWDOWN).mean()
        ),
        "Mean Cuts": float(result["cuts"].sum(axis=1).mean()),
        "Mean Raises": float(result["raises"].sum(axis=1).mean()),
        "Mean Cut Triggers": float(result["cut_triggers"].sum(axis=1).mean()),
        "Mean Raise Triggers": float(result["raise_triggers"].sum(axis=1).mean()),
        "Median Final $": float(np.median(result["balances"][:, -1])),
    }


def feasible(m):
    return (
        m["Success"] >= MIN_SUCCESS
        and m["Spending Reliability"] >= MIN_SPEND_RELIABILITY
        and m["Severe Drawdown Probability"] <= MAX_DRAWDOWN_PROBABILITY
    )


def optimize_guardrails(return_models):
    rows = []
    combinations = list(
        itertools.product(GRID["lower"], GRID["upper"], GRID["cut"], GRID["raise"])
    )
    for model, returns in return_models.items():
        print("Optimizing", model, flush=True)
        for allocation, weight in ALLOCATIONS.items():
            for lower, upper, cut, raise_pct in combinations:
                result = simulate_retirement(
                    returns, weight, True, lower, upper, raise_pct, cut
                )
                m = optimization_metrics(result)
                rows.append(
                    {
                        "Model": model,
                        "Allocation": allocation,
                        "Lower": lower,
                        "Upper": upper,
                        "Cut": cut,
                        "Raise": raise_pct,
                        "Feasible": feasible(m),
                        **m,
                    }
                )
    ranked = (
        pd.DataFrame(rows)
        .sort_values(
            ["Model", "Allocation", "Feasible", "Mean Spend", "Success"],
            ascending=[True, True, False, False, False],
        )
        .reset_index(drop=True)
    )
    winners = (
        ranked.loc[ranked["Feasible"]]
        .groupby(["Model", "Allocation"], sort=False)
        .head(1)
        .copy()
    )
    winners["Status"] = "Feasible in-sample winner"
    return ranked, winners


def validate_winners(winners, independent_models):
    rows = []
    for _, row in winners.iterrows():
        result = simulate_retirement(
            independent_models[row["Model"]],
            ALLOCATIONS[row["Allocation"]],
            True,
            row["Lower"],
            row["Upper"],
            row["Raise"],
            row["Cut"],
        )
        m = optimization_metrics(result)
        rows.append(
            {
                "Model": row["Model"],
                "Allocation": row["Allocation"],
                "Lower": row["Lower"],
                "Upper": row["Upper"],
                "Cut": row["Cut"],
                "Raise": row["Raise"],
                "Validation Feasible": feasible(m),
                **m,
            }
        )
    return pd.DataFrame(rows)


def summarize_result(model, allocation, strategy, result):
    m = optimization_metrics(result)
    m.update(
        {
            "Model": model,
            "Allocation": allocation,
            "Strategy": strategy,
            "P10 Final $": float(np.percentile(result["balances"][:, -1], 10)),
            "P10 Min Spend $": float(
                np.percentile(result["actual_spending"].min(axis=1), 10)
            ),
            "Any Shortfall %": 100 * (1 - m["Success"]),
        }
    )
    return m


def plot_results(results, model="Bootstrap"):
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    years = np.arange(N_YEARS + 1)
    for allocation in ALLOCATIONS:
        for strategy, style in (("Fixed", "--"), ("Guardrails", "-")):
            r = results[(model, allocation, strategy)]
            for col, percentile in enumerate((50, 10, 25)):
                balance = np.percentile(r["balances"], percentile, axis=0)
                spending = np.percentile(r["actual_spending"], percentile, axis=0)
                axes[0, col].plot(
                    years, balance / 1e6, style, label=f"{allocation} {strategy}"
                )
                axes[1, col].plot(
                    years[1:], spending / 1e3, style, label=f"{allocation} {strategy}"
                )
    for col, name in enumerate(("Median", "10th percentile", "25th percentile")):
        axes[0, col].set_title(f"{name} real balance ($m)")
        axes[1, col].set_title(f"{name} annual real spending ($k)")
    for ax in axes.flat:
        ax.set_xlabel("Retirement year")
        ax.grid(True)
        ax.legend(fontsize=8)
    fig.suptitle(f"{model}: fixed vs guardrails")
    plt.tight_layout()
    plt.show()
    plt.savefig(f"retirement_guardrails_{model}.png", dpi=300)
    plt.close(fig)


def run_tests():
    zero = np.zeros((1, 3, 2))
    zero[0, 0, :] = -0.5
    r = simulate_retirement(zero, 0.6)
    assert r["cut_triggers"][0, 1] and r["cuts"][0, 1]
    assert r["planned_spending"][0, 1] < r["planned_spending"][0, 0]
    bad = np.full((1, 40, 2), -0.5)
    r = simulate_retirement(bad, 0.6)
    assert r["shortfalls"].any()
    assert (r["actual_spending"] <= r["planned_spending"]).all()
    # At the floor, additional triggers are not effective cuts.
    floor_case = np.full((1, 40, 2), -0.9)
    r = simulate_retirement(floor_case, 0.6)
    assert np.any(r["cut_triggers"] & ~r["cuts"])
    synthetic = pd.DataFrame(
        {"Stocks": np.arange(20) / 100, "Bonds": np.arange(20) / 200}
    )
    for block in (3, 5, 10):
        draws = moving_block_bootstrap(synthetic, block, SEED, n_paths=3)
        assert draws.shape == (3, N_YEARS, 2)
        assert np.isfinite(draws).all()
    print("Regression tests passed")


def main():
    run_tests()
    real = load_historical_returns()
    mu, cov = calibrate(real)
    models = generate_returns(real, mu, cov, seed=SEED)
    results, rows = {}, []
    for model, returns in models.items():
        for allocation, weight in ALLOCATIONS.items():
            for strategy, use_guardrails in (("Fixed", False), ("Guardrails", True)):
                result = simulate_retirement(returns, weight, use_guardrails)
                results[(model, allocation, strategy)] = result
                rows.append(summarize_result(model, allocation, strategy, result))
    summary = pd.DataFrame(rows)
    summary.to_csv("retirement_guardrails_summary.csv", index=False)
    ranked, winners = optimize_guardrails(models)
    ranked.to_csv("guardrail_optimization_all.csv", index=False)
    winners.to_csv("guardrail_optimization_winners.csv", index=False)
    validation_models = generate_returns(real, mu, cov, seed=SEED + 10000)
    validation = validate_winners(winners, validation_models)
    validation.to_csv("guardrail_validation.csv", index=False)
    print("\nIn-sample winners:\n", winners.round(3).to_string(index=False))
    print("\nIndependent validation:\n", validation.round(3).to_string(index=False))
    plot_results(results, "Block-10")
    plot_results(results, "Block-5")
    plot_results(results, "Block-3")
    plot_results(results, "Bootstrap")
    plot_results(results, "Normal")
    return results, summary, ranked, winners, validation


if __name__ == "__main__":
    results, summary, ranked, winners, validation = main()
