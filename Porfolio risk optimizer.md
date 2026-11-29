# Untitled

# Multi-Asset Portfolio Optimizer & Downside Risk Simulator

A quantitative asset allocation and market risk pipeline built in Python. Using 5 years of daily return data across 8 multi-sector FTSE 100 equities, this project maps the Markowitz Efficient Frontier via Monte Carlo simulation, solves for constrained optimal weights using Sequential Least Squares Programming (`scipy.optimize`), and evaluates institutional tail risk on a **£1,000,000** portfolio using **Value at Risk (VaR)** and **Conditional Value at Risk (Expected Shortfall)**.

## Methodology

### 1. Asset Universe & Return Covariance

- **Universe:** 8 liquid FTSE 100 constituents spanning Banking, Energy, Healthcare, Consumer Staples, Financial Infrastructure, Mining, Business Analytics, and Utilities (`HSBA.L`, `SHEL.L`, `AZN.L`, `ULVR.L`, `LSEG.L`, `RIO.L`, `REL.L`, `NG.L`).
- **Horizon:** 5 years of daily adjusted Close prices (`yfinance`), annualized assuming 252 trading days and a 4.0% UK risk-free rate.

### 2. Constrained Mean-Variance Optimization

- **Monte Carlo Simulation:** Generated 10,000 random long-only portfolio allocations to visualize the feasible risk-return space and Efficient Frontier.
- **SLSQP Numerical Optimization:** Solved for the exact **Maximum Sharpe Ratio** and **Minimum Volatility** portfolios subject to full investment ($\sum w_i = 1$) and a **35% single-asset concentration cap** ($0 \le w_i \le 0.35$).

### 3. Downside Tail-Risk Modeling (VaR & CVaR)

- Evaluated historical daily return distributions on a **£1.0M notional allocation** against an equal-weight ($1/N$) benchmark, computing 95% daily **Value at Risk (VaR)** and **Expected Shortfall (CVaR)**.

## Empirical Results

### Optimal Asset Allocations

| Ticker | Sector | Equal Weight (%) | Max Sharpe Weight (%) | Min Volatility Weight (%) |
| --- | --- | --- | --- | --- |
| **HSBA.L** | Banking | 12.50% | **35.00%** | 8.03% |
| **SHEL.L** | Energy | 12.50% | **33.88%** | 15.19% |
| **LSEG.L** | Financial Markets | 12.50% | **16.11%** | 10.48% |
| **AZN.L** | Pharmaceuticals | 12.50% | **14.88%** | 5.26% |
| **NG.L** | Utilities | 12.50% | 0.13% | **17.03%** |
| **RIO.L** | Mining & Metals | 12.50% | 0.00% | 11.03% |
| **REL.L** | Information Analytics | 12.50% | 0.00% | 9.75% |
| **ULVR.L** | Consumer Staples | 12.50% | 0.00% | **23.23%** |

### Portfolio Performance & Tail Risk (£1,000,000 Notional)

- **Maximum Sharpe Portfolio:** **19.39%** annualized return | **15.59%** annualized volatility | **0.99** Sharpe Ratio
- **Minimum Volatility Portfolio:** **11.09%** annualized return | **11.86%** annualized volatility | **0.60** Sharpe Ratio
- **95% Daily Value at Risk (VaR):** **£15,228.09** (`1.52%`)
- **95% Daily Expected Shortfall (CVaR):** **£23,613.01** (`2.36%`)

## Visual Diagnostics

*Figure 1: Markowitz Efficient Frontier across 10,000 simulated portfolios highlighting the Maximum Sharpe (0.99) and Minimum Volatility (11.86%) portfolios (left), paired with 5-year cumulative wealth growth of £1.0M against an equal-weight benchmark (right).*

## Repository Structure

- `portfolio_optimizer.py` — Full Python script for data ingestion, Monte Carlo simulation, SLSQP optimization, VaR/CVaR calculation, and visualization.
- `optimal_portfolio_weights.csv` — Exported asset allocation table comparing Equal-Weight, Max-Sharpe, and Min-Volatility strategies.
- `efficient_frontier_and_var.png` — High-resolution chart of the Efficient Frontier and 5-year cumulative portfolio performance.

## Author

**Mustapha Ganiyu**

BSc Economics (Honours) Candidate, University of Kent