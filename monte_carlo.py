"""
Monte Carlo risk analysis on the EPC pre-bid model (10,000 iterations).

Two risk drivers, modelled in the cash flows (not in the discount rate, to
avoid double counting country risk):

1. Supplier delay (contractor's risk)
   - Equipment delivery slips by D_s ~ Triangular(0, 1, 5) months.
   - Construction slips by max(0, D_s - 1) (1 month of float).
   - Contractor-caused delay -> liquidated damages (LD) of 1% of contract
     per month, capped at 10%; extra site overhead for the extra months.

2. Site stoppage (geopolitical / war, force majeure)
   - Happens with probability 25% at a random month between 6 and 38.
   - Lasts D_w ~ Triangular(1, 3, 9) months; all physical progress pauses.
   - Force majeure: time extension, no LD, but costs are not reimbursed:
       * site overhead continues during the stoppage,
       * subcontractors on standby are paid 40% of their monthly run-rate,
       * remaining equipment costs escalate by Triangular(0%, 3%, 8%)
         (freight, insurance, re-routing).

Billing follows physical (budgeted) progress, so delays push cash in later;
unbudgeted costs are paid but not billed.
"""
from __future__ import annotations

import json
import numpy as np
from epc_model import Inputs, run, s_curve_cum

N_SIM = 10_000
HORIZON = 84
SEED = 42

P_STOP = 0.25
STOP_START = (6, 38)
STOP_DUR = (1, 3, 9)
SUP_DELAY = (0, 1, 5)
FLOAT = 1
LD_RATE, LD_CAP = 0.01, 0.10
STANDBY = 0.40
ESC = (0.0, 0.03, 0.08)


def paused(cum: np.ndarray, s: int, d: int) -> np.ndarray:
    """Freeze a cumulative S-curve for d months starting in month s (1-based)."""
    if d <= 0:
        return cum
    out = cum.copy()
    n = len(cum)
    frozen = cum[s - 2] if s >= 2 else 0.0
    for i in range(s - 1, n):              # i = month index (0-based) >= s
        m = i + 1
        out[i] = frozen if m < s + d else cum[i - d]
    return out


def one_run(inp: Inputs, rng: np.random.Generator) -> dict:
    n = HORIZON
    t = np.arange(1, n + 1)
    total_cost = inp.contract_value * (1 - inp.gross_margin)
    base_cost = total_cost / (1 + inp.contingency)
    cats = {c.name: c for c in inp.categories}

    d_sup = rng.triangular(*SUP_DELAY)
    d_cons = max(0.0, d_sup - FLOAT)
    stop = rng.random() < P_STOP
    s = int(rng.integers(STOP_START[0], STOP_START[1] + 1)) if stop else 0
    d_w = int(round(rng.triangular(*STOP_DUR))) if stop else 0

    shifts = {"Engineering": 0.0, "Equipment & materials": d_sup,
              "Construction (subcontract & labour)": d_cons, "Site overhead & indirects": 0.0}
    curves, cums = {}, {}
    for name, c in cats.items():
        cum = s_curve_cum(c, n, shift=0)
        if shifts[name]:
            x = (t - (c.start + shifts[name]) + 1) / c.duration
            from epc_model import beta_cdf
            cum = beta_cdf(x, c.alpha, c.beta)
        if stop and name != "Site overhead & indirects":
            cum = paused(cum, s, d_w)
        cums[name] = cum
        curves[name] = np.diff(np.concatenate([[0.0], cum]))

    # completion month: construction end (+2 months commissioning) or overhead end
    cons = cats["Construction (subcontract & labour)"]
    cons_end = cons.start + cons.duration - 1 + d_cons + (d_w if stop and s <= cons.start + cons.duration - 1 + d_cons else 0)
    comp = int(np.ceil(max(inp.duration, cons_end + (inp.duration - (cons.start + cons.duration - 1)))))
    contractor_delay = max(0.0, np.ceil(cons.start + cons.duration - 1 + d_cons) - (cons.start + cons.duration - 1))

    extra = np.zeros(n)
    oh = cats["Site overhead & indirects"]
    oh_monthly = base_cost * oh.share / oh.duration
    # extra overhead for months beyond the original completion
    for m in range(inp.duration + 1, comp + 1):
        extra[m - 1] += oh_monthly
    if stop:
        cons_monthly = base_cost * cons.share / cons.duration
        for m in range(s, s + d_w):
            if m <= n:
                active_cons = 1.0 if cums["Construction (subcontract & labour)"][m - 1] < 1 and m >= cons.start else 0.0
                extra[m - 1] += STANDBY * cons_monthly * active_cons
        esc = rng.triangular(*ESC)
        eq_cost = base_cost * cats["Equipment & materials"].share * curves["Equipment & materials"]
        extra += esc * eq_cost * (t >= s)
    else:
        esc = 0.0

    ld = min(LD_RATE * contractor_delay, LD_CAP) * inp.contract_value
    r = run(inp, cost_curves=curves, extra_costs=extra, ld_amount=ld, completion_month=comp, n=n)
    return dict(npv=r["npv"], profit=r["profit_pre_tax"], peak_funding=r["peak_funding"],
                peak_debt=r["peak_debt"], fcf=r["fcf"].sum(), comp=comp, ld=ld,
                stop=stop, stop_months=d_w, sup_delay=d_sup, esc=esc, extra=extra.sum())


def simulate(n_sim: int = N_SIM, seed: int = SEED, inp: Inputs | None = None) -> dict:
    inp = inp or Inputs()
    rng = np.random.default_rng(seed)
    rows = [one_run(inp, rng) for _ in range(n_sim)]
    keys = rows[0].keys()
    return {k: np.array([r[k] for r in rows]) for k in keys}


def summarise(res: dict, base: dict) -> dict:
    pct = lambda a, q: float(np.percentile(a, q))
    npv = res["npv"]
    return {
        "iterations": int(len(npv)),
        "base_npv": base["npv"], "base_profit": base["profit_pre_tax"], "base_peak_funding": base["peak_funding"],
        "npv_mean": float(npv.mean()), "npv_p5": pct(npv, 5), "npv_p50": pct(npv, 50), "npv_p95": pct(npv, 95),
        "prob_npv_negative": float((npv < 0).mean()),
        "profit_mean": float(res["profit"].mean()), "profit_p5": pct(res["profit"], 5),
        "prob_loss": float((res["profit"] < 0).mean()),
        "peak_funding_p50": pct(res["peak_funding"], 50), "peak_funding_p95": pct(res["peak_funding"], 95),
        "peak_debt_p95": pct(res["peak_debt"], 95),
        "completion_p50": pct(res["comp"], 50), "completion_p95": pct(res["comp"], 95),
        "share_with_stoppage": float(res["stop"].mean()),
        "npv_mean_if_stoppage": float(npv[res["stop"]].mean()) if res["stop"].any() else None,
        "npv_mean_no_stoppage": float(npv[~res["stop"]].mean()),
        "ld_mean": float(res["ld"].mean()),
    }


if __name__ == "__main__":
    base = run(Inputs(), n=HORIZON)
    res = simulate()
    summ = summarise(res, base)
    np.savez("mc_results.npz", **res)
    json.dump(summ, open("mc_summary.json", "w"), indent=2)
    for k, v in summ.items():
        print(f"{k:24s} {v/1e6:,.1f}m" if isinstance(v, float) and abs(v) > 1e4 else f"{k:24s} {v}")
