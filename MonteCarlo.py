import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

# -----------------------------
# 1. Download Apple stock data
# -----------------------------
ticker = "AAPL"
data = yf.download(ticker, start="2018-01-01", end="2025-01-01")
prices = data["Adj Close"]

# -----------------------------
# 2. Calculate log returns
# -----------------------------
log_returns = np.log(1 + prices.pct_change().dropna())
mu = log_returns.mean()
sigma = log_returns.std()

# -----------------------------
# 3. Monte Carlo Simulation
# -----------------------------
np.random.seed(42)
T = 252          # 1 year of trading days
N = 10000        # number of simulations
S0 = prices.iloc[-1]

simulations = np.zeros((T, N))
simulations[0] = S0

for t in range(1, T):
    rand = np.random.standard_normal(N)
    simulations[t] = simulations[t-1] * np.exp((mu - 0.5 * sigma**2) + sigma * rand)

# -----------------------------
# 4. Histogram + Probability Density
# -----------------------------
final_prices = simulations[-1]

plt.figure(figsize=(12,6))
# histogram of simulated final prices
plt.hist(final_prices, bins=80, density=True, alpha=0.6, color="skyblue", edgecolor="black")

# kernel density estimation for smooth probability curve
density = gaussian_kde(final_prices)
x_vals = np.linspace(min(final_prices), max(final_prices), 500)
plt.plot(x_vals, density(x_vals), color="red", linewidth=2, label="Probability Density")

# mark percentiles
p5, p50, p95 = np.percentile(final_prices, [5, 50, 95])
plt.axvline(p5, color="orange", linestyle="--", label=f"5th percentile: {p5:.2f}")
plt.axvline(p50, color="green", linestyle="--", label=f"Median: {p50:.2f}")
plt.axvline(p95, color="purple", linestyle="--", label=f"95th percentile: {p95:.2f}")

plt.title(f"Monte Carlo Simulation of {ticker} in 1 Year\nDistribution of Final Prices")
plt.xlabel("Price")
plt.ylabel("Probability Density")
plt.legend()
plt.show()

# -----------------------------
# 5. Probability of ending above thresholds
# -----------------------------
thresholds = [S0, S0*1.1, S0*0.9]  # today’s price, +10%, -10%
for th in thresholds:
    prob = np.mean(final_prices > th)
    print(f"Probability {ticker} ends above {th:.2f}: {prob*100:.2f}%")

# -----------------------------
# 6. Plotting
# -----------------------------
plt.figure(figsize=(12,6))
plt.plot(simulations)
plt.xlabel("Days")
plt.ylabel("Price")
plt.title(f"Monte Carlo Simulation of {ticker} in 1 Year")
plt.show()
