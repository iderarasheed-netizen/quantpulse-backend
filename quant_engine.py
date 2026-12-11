import numpy as np
from scipy.optimize import minimize

# Multi-Asset Universe (Annualized Expected Returns & Volatilities)
ASSET_UNIVERSE = [
    {"ticker": "US_TECH", "name": "US Tech Growth Index", "mu": 0.145, "sigma": 0.22},
    {"ticker": "GLOBAL_EQ", "name": "Global Developed Equities", "mu": 0.102, "sigma": 0.16},
    {"ticker": "EM_MKTS", "name": "Emerging Markets Equity", "mu": 0.118, "sigma": 0.24},
    {"ticker": "US_TREAS", "name": "US 10Y Treasury Bonds", "mu": 0.048, "sigma": 0.065},
    {"ticker": "GOLD_CMD", "name": "Gold & Hard Commodities", "mu": 0.072, "sigma": 0.14},
    {"ticker": "BTC_DIGI", "name": "Digital Assets (BTC)", "mu": 0.240, "sigma": 0.55},
]

# Positive-Definite Correlation Matrix (6x6)
CORRELATION_MATRIX = np.array([
    [1.00, 0.78, 0.62, -0.15, 0.05, 0.35],
    [0.78, 1.00, 0.74, -0.10, 0.12, 0.30],
    [0.62, 0.74, 1.00, -0.05, 0.18, 0.28],
    [-0.15, -0.10, -0.05, 1.00, 0.22, -0.08],
    [0.05, 0.12, 0.18, 0.22, 1.00, 0.15],
    [0.35, 0.30, 0.28, -0.08, 0.15, 1.00],
], dtype=np.float64)

def build_covariance_matrix(sigmas: np.ndarray, corr: np.ndarray) -> np.ndarray:
    """Constructs covariance matrix Sigma = diag(sigma) * Corr * diag(sigma)."""
    diag_sigma = np.diag(sigmas)
    return diag_sigma @ corr @ diag_sigma

def simulate_monte_carlo_gbm(
    weights: np.ndarray,
    mus: np.ndarray,
    cov_matrix: np.ndarray,
    initial_capital: float = 100000.0,
    horizon_days: int = 252,
    num_paths: int = 5000,
    seed: int = 42,
) -> dict:
    """Simulates correlated multi-asset Geometric Brownian Motion using Cholesky decomposition."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / 252.0
    n_assets = len(weights)

    # Cholesky factor L such that L @ L.T = cov_matrix
    cholesky_l = np.linalg.cholesky(cov_matrix)
    variances = np.diag(cov_matrix)
    drift = (mus - 0.5 * variances) * dt

    # Standard normal shocks: shape (num_paths, horizon_days, n_assets)
    z = rng.standard_normal((num_paths, horizon_days, n_assets))
    correlated_shocks = z @ cholesky_l.T * np.sqrt(dt)

    log_returns = drift + correlated_shocks
    # Asset price paths relative to t=0: shape (num_paths, horizon_days + 1, n_assets)
    cum_log_returns = np.cumsum(log_returns, axis=1)
    asset_paths = np.ones((num_paths, horizon_days + 1, n_assets), dtype=np.float64)
    asset_paths[:, 1:, :] = np.exp(cum_log_returns)

    # Portfolio value across paths (rebalanced continuously / buy-and-hold weighted)
    portfolio_paths = initial_capital * (asset_paths @ weights)
    terminal_values = portfolio_paths[:, -1]
    terminal_returns = (terminal_values - initial_capital) / initial_capital

    # 95% and 99% Value-at-Risk (VaR) & Conditional VaR (Expected Shortfall)
    var_95_ret = float(-np.percentile(terminal_returns, 5))
    cvar_95_ret = float(-terminal_returns[terminal_returns <= -var_95_ret].mean())
    var_99_ret = float(-np.percentile(terminal_returns, 1))
    cvar_99_ret = float(-terminal_returns[terminal_returns <= -var_99_ret].mean())

    # Fan chart time-series sampled every 5 trading days
    sample_steps = list(range(0, horizon_days + 1, 5))
    if sample_steps[-1] != horizon_days:
        sample_steps.append(horizon_days)

    fan_chart = []
    for step in sample_steps:
        slice_vals = portfolio_paths[:, step]
        fan_chart.append({
            "day": step,
            "p05": round(float(np.percentile(slice_vals, 5)), 2),
            "p25": round(float(np.percentile(slice_vals, 25)), 2),
            "p50": round(float(np.percentile(slice_vals, 50)), 2),
            "p75": round(float(np.percentile(slice_vals, 75)), 2),
            "p95": round(float(np.percentile(slice_vals, 95)), 2),
        })

    return {
        "median_terminal_value": round(float(np.median(terminal_values)), 2),
        "mean_terminal_value": round(float(np.mean(terminal_values)), 2),
        "prob_profit": round(float(np.mean(terminal_values > initial_capital) * 100.0), 1),
        "var_95_pct": round(var_95_ret * 100.0, 2),
        "cvar_95_pct": round(cvar_95_ret * 100.0, 2),
        "var_99_pct": round(var_99_ret * 100.0, 2),
        "cvar_99_pct": round(cvar_99_ret * 100.0, 2),
        "fan_chart": fan_chart,
    }
def portfolio_stats(weights: np.ndarray, mus: np.ndarray, cov_matrix: np.ndarray, risk_free_rate: float = 0.042) -> tuple[float, float, float]:
    """Returns (annual_return, annual_volatility, sharpe_ratio)."""
    ret = float(weights @ mus)
    vol = float(np.sqrt(weights.T @ cov_matrix @ weights))
    sharpe = (ret - risk_free_rate) / vol if vol > 1e-9 else 0.0
    return ret, vol, sharpe

def optimize_markowitz(
    custom_weights: list[float] | None = None,
    risk_free_rate: float = 0.042,
    initial_capital: float = 100000.0,
    horizon_days: int = 252,
    num_paths: int = 4000,
) -> dict:
    """Computes Max-Sharpe, Min-Variance, Efficient Frontier curve, and Monte Carlo risk profile."""
    mus = np.array([a["mu"] for a in ASSET_UNIVERSE], dtype=np.float64)
    sigmas = np.array([a["sigma"] for a in ASSET_UNIVERSE], dtype=np.float64)
    cov_matrix = build_covariance_matrix(sigmas, CORRELATION_MATRIX)
    n = len(ASSET_UNIVERSE)

    bounds = tuple((0.0, 1.0) for _ in range(n))
    simplex_constraint = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    init_w = np.ones(n) / n

    # 1. Minimum Variance Portfolio
    min_var_res = minimize(
        lambda w: float(np.sqrt(w.T @ cov_matrix @ w)),
        init_w,
        method="SLSQP",
        bounds=bounds,
        constraints=[simplex_constraint],
    )
    w_min_var = min_var_res.x / np.sum(min_var_res.x)

    # 2. Maximum Sharpe Ratio (Tangency) Portfolio
    max_sharpe_res = minimize(
        lambda w: -portfolio_stats(w, mus, cov_matrix, risk_free_rate)[2],
        init_w,
        method="SLSQP",
        bounds=bounds,
        constraints=[simplex_constraint],
    )
    w_max_sharpe = max_sharpe_res.x / np.sum(max_sharpe_res.x)

    # 3. Active Portfolio (either user's custom slider weights or Max-Sharpe)
    if custom_weights is not None and len(custom_weights) == n and sum(custom_weights) > 0:
        w_active = np.array(custom_weights, dtype=np.float64)
        w_active = np.clip(w_active, 0.0, None)
        w_active = w_active / np.sum(w_active)
    else:
        w_active = w_max_sharpe

    # 4. Efficient Frontier Curve (25 target return points)
    min_ret = portfolio_stats(w_min_var, mus, cov_matrix, risk_free_rate)[0]
    max_ret = float(np.max(mus)) * 0.96
    target_returns = np.linspace(min_ret, max_ret, 25)
    frontier = []

    for target_r in target_returns:
        res = minimize(
            lambda w: float(np.sqrt(w.T @ cov_matrix @ w)),
            init_w,
            method="SLSQP",
            bounds=bounds,
            constraints=[
                simplex_constraint,
                {"type": "eq", "fun": lambda w, tr=target_r: float(w @ mus) - tr},
            ],
        )
        if res.success:
            r, v, s = portfolio_stats(res.x, mus, cov_matrix, risk_free_rate)
            frontier.append({
                "return_pct": round(r * 100.0, 2),
                "volatility_pct": round(v * 100.0, 2),
                "sharpe": round(s, 3),
            })

    active_ret, active_vol, active_sharpe = portfolio_stats(w_active, mus, cov_matrix, risk_free_rate)
    ms_ret, ms_vol, ms_sharpe = portfolio_stats(w_max_sharpe, mus, cov_matrix, risk_free_rate)
    mv_ret, mv_vol, mv_sharpe = portfolio_stats(w_min_var, mus, cov_matrix, risk_free_rate)

    mc_simulation = simulate_monte_carlo_gbm(
        weights=w_active,
        mus=mus,
        cov_matrix=cov_matrix,
        initial_capital=initial_capital,
        horizon_days=horizon_days,
        num_paths=num_paths,
    )

    return {
        "assets": [
            {
                **ASSET_UNIVERSE[i],
                "active_weight_pct": round(float(w_active[i]) * 100.0, 1),
                "max_sharpe_weight_pct": round(float(w_max_sharpe[i]) * 100.0, 1),
                "min_var_weight_pct": round(float(w_min_var[i]) * 100.0, 1),
            }
            for i in range(n)
        ],
        "active_metrics": {
            "expected_return_pct": round(active_ret * 100.0, 2),
            "volatility_pct": round(active_vol * 100.0, 2),
            "sharpe_ratio": round(active_sharpe, 3),
        },
        "benchmarks": {
            "max_sharpe": {
                "return_pct": round(ms_ret * 100.0, 2),
                "volatility_pct": round(ms_vol * 100.0, 2),
                "sharpe": round(ms_sharpe, 3),
                "weights_pct": [round(float(w) * 100.0, 1) for w in w_max_sharpe],
            },
            "min_variance": {
                "return_pct": round(mv_ret * 100.0, 2),
                "volatility_pct": round(mv_vol * 100.0, 2),
                "sharpe": round(mv_sharpe, 3),
                "weights_pct": [round(float(w) * 100.0, 1) for w in w_min_var],
            },
        },
        "efficient_frontier": frontier,
        "monte_carlo": mc_simulation,
    }
