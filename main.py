from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from quant_engine import ASSET_UNIVERSE, optimize_markowitz

app = FastAPI(title="QuantPulse Stochastic & Markowitz Engine", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class SimulateRequest(BaseModel):
    custom_weights: Optional[list[float]] = None
    risk_free_rate: float = Field(default=0.042, ge=0.0, le=0.25)
    initial_capital: float = Field(default=100000.0, ge=1000.0, le=100000000.0)
    horizon_days: int = Field(default=252, ge=30, le=1260)
    num_paths: int = Field(default=4000, ge=500, le=15000)

@app.get("/")
@app.get("/health")
def health():
    return {"status": "ok", "engine": "Markowitz SLSQP + Cholesky Monte Carlo GBM"}

@app.get("/assets")
def get_assets():
    return {"assets": ASSET_UNIVERSE}

@app.post("/simulate")
def run_simulation(req: SimulateRequest):
    if req.custom_weights is not None:
        if len(req.custom_weights) != len(ASSET_UNIVERSE):
            raise HTTPException(
                status_code=400,
                detail=f"Expected {len(ASSET_UNIVERSE)} asset weights.",
            )
        if sum(req.custom_weights) <= 0:
            raise HTTPException(
                status_code=400,
                detail="At least one asset weight must be greater than zero.",
            )

    return optimize_markowitz(
        custom_weights=req.custom_weights,
        risk_free_rate=req.risk_free_rate,
        initial_capital=req.initial_capital,
        horizon_days=req.horizon_days,
        num_paths=req.num_paths,
    )
