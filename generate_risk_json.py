import json
import os
from datetime import datetime, timezone
import numpy as np
from scipy.stats import norm

SIGMA = 0.18
S0 = 100.0
K = 100.0
R = 0.02
DT = 1 / 252
LIFE_DAYS = 20
N_PATHS = 150_000
SEED = 11

def d1(S, K, T, sig):
    return (np.log(S / K) + (R + 0.5 * sig ** 2) * T) / (sig * np.sqrt(T))

def call_price(S, K, T, sig):
    a = d1(S, K, T, sig)
    return S * norm.cdf(a) - K * np.exp(-R * T) * norm.cdf(a - sig * np.sqrt(T))

def call_delta(S, K, T, sig):
    return norm.cdf(d1(S, K, T, sig))

def gamma(S, K, T, sig):
    return norm.pdf(d1(S, K, T, sig)) / (S * sig * np.sqrt(T))

rng = np.random.default_rng(SEED)
Z1 = rng.standard_normal(N_PATHS)
Z2 = rng.standard_normal(N_PATHS)

def one_day_of_hedging(tau_days):
    elapsed = (LIFE_DAYS - tau_days) * DT
    s = S0 * np.exp((R - 0.5 * SIGMA ** 2) * elapsed + SIGMA * np.sqrt(elapsed) * Z1)
    s_next = s * np.exp((R - 0.5 * SIGMA ** 2) * DT + SIGMA * np.sqrt(DT) * Z2)
    t0, t1 = tau_days * DT, (tau_days - 1) * DT
    c0 = call_price(s, K, t0, SIGMA)
    c1 = np.maximum(s_next - K, 0.0) if t1 <= 1e-9 else call_price(s_next, K, t1, SIGMA)
    hedge = call_delta(s, K, t0, SIGMA)
    cash = c0 - hedge * s
    pnl = -(c1 - c0) + hedge * (s_next - s) + cash * np.expm1(R * DT)
    return s / K, pnl

EDGES = np.linspace(0.94, 1.06, 49)
CENTRES = (EDGES[:-1] + EDGES[1:]) / 2
AT_STRIKE = int(np.argmin(np.abs(CENTRES - 1.0)))

def spread_by_moneyness(m, pnl, min_count=900):
    idx = np.digitize(m, EDGES) - 1
    ok = (idx >= 0) & (idx < len(CENTRES))
    n = np.bincount(idx[ok], minlength=len(CENTRES)).astype(float)
    s1 = np.bincount(idx[ok], weights=pnl[ok], minlength=len(CENTRES))
    s2 = np.bincount(idx[ok], weights=pnl[ok] ** 2, minlength=len(CENTRES))
    with np.errstate(invalid="ignore", divide="ignore"):
        std = np.sqrt(np.maximum(s2 / n - (s1 / n) ** 2, 0.0))
    std[n < min_count] = np.nan
    return std, n

def last_day_rebalanced(n_rebalances, paths=200_000, seed=3):
    g = np.random.default_rng(seed)
    h = DT / n_rebalances
    s = np.full(paths, K)
    cash = np.full(paths, float(call_price(K, K, DT, SIGMA)))
    shares = np.zeros(paths)
    for i in range(n_rebalances):
        hedge = call_delta(s, K, DT - i * h, SIGMA)
        cash -= (hedge - shares) * s
        shares = hedge
        s = s * np.exp((R - 0.5 * SIGMA ** 2) * h + SIGMA * np.sqrt(h) * g.standard_normal(paths))
        cash *= np.exp(R * h)
    pnl = cash + shares * s - np.maximum(s - K, 0.0)
    return float(pnl.std()), float(pnl.mean())

def main():
    os.makedirs("data", exist_ok=True)
    taus = [18, 10, 5, 1]
    by_tau = {}

    for tau in taus:
        m, pnl = one_day_of_hedging(tau)
        std, n = spread_by_moneyness(m, pnl, min_count=900)
        by_tau[f"tau_{tau}"] = {
            "tau_days": tau,
            "overall_std": round(float(pnl.std()), 5),
            "strike_moneyness": round(float(CENTRES[AT_STRIKE]), 5),
            "strike_std": None if np.isnan(std[AT_STRIKE]) else round(float(std[AT_STRIKE]), 5),
            "strike_gamma": round(float(gamma(K * CENTRES[AT_STRIKE], K, max(tau * DT, 1e-6), SIGMA)), 5),
            "strike_call_price": round(float(call_price(K * CENTRES[AT_STRIKE], K, max(tau * DT, 1e-6), SIGMA)), 5),
            "buckets": [
                {
                    "moneyness": round(float(CENTRES[i]), 5),
                    "count": int(n[i]),
                    "pnl_std": None if np.isnan(std[i]) else round(float(std[i]), 5)
                }
                for i in range(len(CENTRES))
            ]
        }

    rebal_results = []
    for rb in [1, 4, 12, 24, 78, 390]:
        s_std, s_mean = last_day_rebalanced(rb)
        rebal_results.append({
            "rebalances": rb,
            "pnl_std": round(s_std, 5),
            "pnl_mean": round(s_mean, 5)
        })

    payload = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "parameters": {
            "SIGMA": SIGMA,
            "S0": S0,
            "K": K,
            "R": R,
            "DT": DT,
            "LIFE_DAYS": LIFE_DAYS,
            "N_PATHS": N_PATHS,
            "SEED": SEED
        },
        "by_tau": by_tau,
        "rebalance_curve": rebal_results
    }

    with open("data/simulation_risk.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("Gerado data/simulation_risk.json com sucesso.")

if __name__ == "__main__":
    main()
