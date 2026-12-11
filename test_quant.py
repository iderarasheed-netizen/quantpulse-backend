import numpy as np
from fastapi.testclient import TestClient
from main import app
from quant_engine import (
    ASSET_UNIVERSE,
    CORRELATION_MATRIX,
    build_covariance_matrix,
    optimize_markowitz,
)

client = TestClient(app)

def test_cholesky_covariance_reconstruction():
    sigmas = np.array([a["sigma"] for a in ASSET_UNIVERSE], dtype=np.float64)
    cov = build_covariance_matrix(sigmas, CORRELATION_MATRIX)
    cholesky_l = np.linalg.cholesky(cov)
    reconstructed = cholesky_l @ cholesky_l.T
    assert np.allclose(cov, reconstructed, atol=1e-10)

def test_markowitz_simplex_and_tail_risk_invariants():
    res = optimize_markowitz(initial_capital=100000.0, horizon_days=252, num_paths=2000)

    # 1. Simplex constraint: weights sum to 100% and are non-negative
    max_sharpe_weights = res["benchmarks"]["max_sharpe"]["weights_pct"]
    min_var_weights = res["benchmarks"]["min_variance"]["weights_pct"]
    assert all(w >= 0.0 for w in max_sharpe_weights)
    assert abs(sum(max_sharpe_weights) - 100.0) < 0.5
    assert abs(sum(min_var_weights) - 100.0) < 0.5

    # 2. Max-Sharpe dominance over Min-Variance
    assert res["benchmarks"]["max_sharpe"]["sharpe"] >= res["benchmarks"]["min_variance"]["sharpe"]

    # 3. Coherent risk measure invariant: CVaR >= VaR
    mc = res["monte_carlo"]
    assert mc["cvar_95_pct"] >= mc["var_95_pct"]
    assert mc["cvar_99_pct"] >= mc["var_99_pct"]
    assert mc["var_99_pct"] >= mc["var_95_pct"]

def test_api_simulate_endpoint():
    response = client.post("/simulate", json={"initial_capital": 50000, "num_paths": 1000})
    assert response.status_code == 200
    data = response.json()
    assert "efficient_frontier" in data and len(data["efficient_frontier"]) > 10
    assert "monte_carlo" in data and len(data["monte_carlo"]["fan_chart"]) > 10
