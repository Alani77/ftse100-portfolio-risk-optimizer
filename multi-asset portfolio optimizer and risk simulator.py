import yfinance as yf
import pandas as pd
import numpy as np
import scipy.optimize as sco
import matplotlib.pyplot as plt

# 1. Define a diversified 8-asset universe
tickers = ["HSBA.L", "SHEL.L", "AZN.L", "ULVR.L", "LSEG.L", "RIO.L", "REL.L", "NG.L"]

# 2. Download 5 years of adjusted Close prices and compute daily simple returns
prices = yf.download(tickers, period="5y", interval="1d", auto_adjust=True)["Close"].ffill().dropna()
returns = prices.pct_change().dropna()

# 3. Compute annualized expected returns and the annualized covariance matrix (252 trading days)
mean_returns = returns.mean() * 252
cov_matrix = returns.cov() * 252
risk_free_rate = 0.04  # 4.0% UK gilt proxy
num_assets = len(tickers)

def portfolio_performance(weights):
    weights = np.array(weights)
    port_return = np.sum(mean_returns * weights)
    port_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
    sharpe = (port_return - risk_free_rate) / port_vol
    return port_return, port_vol, sharpe

# 4. Simulate 10,000 random portfolios to map the Efficient Frontier
np.random.seed(42)
num_portfolios = 10000
sim_results = np.zeros((3, num_portfolios))

for i in range(num_portfolios):
    w = np.random.random(num_assets)
    w /= np.sum(w)
    p_ret, p_vol, p_sharpe = portfolio_performance(w)
    sim_results[0, i] = p_vol
    sim_results[1, i] = p_ret
    sim_results[2, i] = p_sharpe

# 5. Use SciPy SLSQP Optimization to find exact Maximum Sharpe & Minimum Volatility weights
constraints = ({"type": "eq", "fun": lambda x: np.sum(x) - 1})  # Weights must sum to 100%
bounds = tuple((0.0, 0.35) for _ in range(num_assets))          # Max 35% per stock (concentration limit)
init_guess = num_assets * [1.0 / num_assets]

opt_sharpe = sco.minimize(
    lambda w: -portfolio_performance(w)[2], init_guess,
    method="SLSQP", bounds=bounds, constraints=constraints
)
opt_min_vol = sco.minimize(
    lambda w: portfolio_performance(w)[1], init_guess,
    method="SLSQP", bounds=bounds, constraints=constraints
)

max_sharpe_w = opt_sharpe.x
min_vol_w = opt_min_vol.x

ms_ret, ms_vol, ms_sharpe = portfolio_performance(max_sharpe_w)
mv_ret, mv_vol, mv_sharpe = portfolio_performance(min_vol_w)
# 6. Compute historical daily returns of the Optimal Max-Sharpe Portfolio vs Equal-Weight
opt_daily_returns = returns.dot(max_sharpe_w)
eq_daily_returns = returns.dot(init_guess)

portfolio_value = 1_000_000  # £1,000,000 notional portfolio

# 95% and 99% Historical Value at Risk (VaR) and Conditional VaR (Expected Shortfall)
var_95_pct = np.percentile(opt_daily_returns, 5)
cvar_95_pct = opt_daily_returns[opt_daily_returns <= var_95_pct].mean()

var_95_gbp = abs(var_95_pct * portfolio_value)
cvar_95_gbp = abs(cvar_95_pct * portfolio_value)

# Print Summary Table
weights_df = pd.DataFrame({
    "Ticker": returns.columns,
    "Equal_Weight (%)": np.round(np.array(init_guess) * 100, 2),
    "Max_Sharpe_Weight (%)": np.round(max_sharpe_w * 100, 2),
    "Min_Vol_Weight (%)": np.round(min_vol_w * 100, 2)
})
weights_df.to_csv("optimal_portfolio_weights.csv", index=False)

print("=== OPTIMAL PORTFOLIO ALLOCATION ===")
print(weights_df.to_string(index=False))
print("\n=== PORTFOLIO PERFORMANCE & RISK METRICS ===")
print(f"Max Sharpe Portfolio -> Annual Return: {ms_ret*100:.2f}% | Annual Vol: {ms_vol*100:.2f}% | Sharpe: {ms_sharpe:.2f}")
print(f"Min Vol Portfolio    -> Annual Return: {mv_ret*100:.2f}% | Annual Vol: {mv_vol*100:.2f}% | Sharpe: {mv_sharpe:.2f}")
print(f"95% Daily VaR (£1M Portfolio):  £{var_95_gbp:,.2f} ({var_95_pct*100:.2f}%)")
print(f"95% Daily CVaR / Expected Shortfall: £{cvar_95_gbp:,.2f} ({cvar_95_pct*100:.2f}%)")
# 7. Plot Efficient Frontier + Cumulative Backtest
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Left Panel: Efficient Frontier
scatter = ax1.scatter(sim_results[0, :] * 100, sim_results[1, :] * 100, c=sim_results[2, :], cmap="viridis", alpha=0.4, s=10)
plt.colorbar(scatter, ax=ax1, label="Sharpe Ratio")
ax1.scatter(ms_vol * 100, ms_ret * 100, color="crimson", marker="*", s=250, label=f"Max Sharpe ({ms_sharpe:.2f})")
ax1.scatter(mv_vol * 100, mv_ret * 100, color="darkorange", marker="D", s=120, label=f"Min Volatility ({mv_vol*100:.1f}%)")
ax1.set_title("Markowitz Efficient Frontier (10,000 Simulated Portfolios)")
ax1.set_xlabel("Annualized Volatility (%)")
ax1.set_ylabel("Annualized Expected Return (%)")
ax1.legend(loc="upper left")
ax1.grid(alpha=0.3)

# Right Panel: Cumulative Growth of £1,000,000
opt_cum = (1 + opt_daily_returns).cumprod() * portfolio_value
eq_cum = (1 + eq_daily_returns).cumprod() * portfolio_value

ax2.plot(opt_cum.index, opt_cum / 1e6, color="crimson", linewidth=2, label="Max-Sharpe Optimal Portfolio")
ax2.plot(eq_cum.index, eq_cum / 1e6, color="steelblue", linestyle="--", label="Equal-Weight Benchmark (1/N)")
ax2.set_title("Cumulative Portfolio Growth (£1.0M Initial Capital)")
ax2.set_xlabel("Date")
ax2.set_ylabel("Portfolio Value (£ Millions)")
ax2.legend(loc="upper left")
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("efficient_frontier_and_var.png", dpi=300)
plt.show()