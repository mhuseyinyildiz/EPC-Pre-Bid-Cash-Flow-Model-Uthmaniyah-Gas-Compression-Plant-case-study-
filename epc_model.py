"""
EPC contractor pre-bid cash flow model (Python replica of the Excel model).

Case study: Uthmaniyah Gas Compression Plant (Saudi Aramco), EPC contract.
Public data: ~USD 1.24bn total contract value (MEED estimate), ~42 months duration.
Everything else (S-curves, payment terms, margin, bonds, financing) is an
assumption based on industry practice and is documented in DEFAULTS below.

The model is built from the contractor's point of view:
    contract milestones / progress billing  ->  cash in
    S-curve cost spend + supplier/subcontractor terms  ->  cash out
    -> monthly unlevered free cash flow, peak funding need, NPV, IRR
    -> revolving credit facility (treasury view): debt balance and interest
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
import numpy as np

N_MONTHS = 56  # 42 construction + 12 defects liability period + collection lag buffer


@dataclass
class Category:
    name: str
    share: float      # share of base cost
    start: int        # first month of spend (1-based)
    duration: int     # months of spend
    alpha: float      # beta-distribution S-curve shape
    beta: float


@dataclass
class Inputs:
    contract_value: float = 1_240_000_000.0
    duration: int = 42
    dlp: int = 12                          # defects liability period (months)
    gross_margin: float = 0.10             # target margin on contract value
    contingency: float = 0.05              # as % of base cost (included in total cost)
    advance_pct: float = 0.10              # advance payment from client
    recoup_pct: float = 0.10               # advance recovery as % of each progress bill
    retention_pct: float = 0.10            # retention withheld by client
    retention_rel1: float = 0.50           # share released at completion (rest at DLP end)
    collection_lag: int = 1                # months from invoice to cash
    # supplier terms (equipment & materials)
    sup_po_adv: float = 0.20
    sup_lead: int = 6                      # months between PO advance and delivery
    sup_delivery: float = 0.70
    sup_delivery_lag: int = 1
    sup_retention: float = 0.10            # paid at completion
    # subcontractor terms (construction)
    sub_lag: int = 1
    sub_retention: float = 0.10            # paid at completion
    # bonds
    perf_bond_pct: float = 0.10
    bond_fee: float = 0.01                 # p.a. on outstanding APG + performance bond
    # tax
    tax_rate: float = 0.20
    # discount rate (USD CAPM, unlevered)
    rf: float = 0.050
    erp: float = 0.0423
    beta_u: float = 0.92
    crp: float = 0.0078
    # financing (treasury view)
    debt_rate: float = 0.064               # SOFR ~3.9% + 2.5% margin
    deposit_rate: float = 0.035
    categories: list = field(default_factory=lambda: [
        Category("Engineering", 0.06, 1, 18, 2.0, 2.0),
        Category("Equipment & materials", 0.50, 4, 27, 2.0, 2.0),
        Category("Construction (subcontract & labour)", 0.35, 12, 29, 2.0, 2.0),
        Category("Site overhead & indirects", 0.09, 1, 42, 1.0, 1.0),
    ])

    @property
    def cost_of_capital(self) -> float:
        return self.rf + self.beta_u * self.erp + self.crp


def beta_cdf(x: np.ndarray, a: float, b: float) -> np.ndarray:
    """Regularised incomplete beta function (same as Excel BETADIST)."""
    x = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
    try:
        from scipy.special import betainc
        return betainc(a, b, x)
    except ImportError:  # pure-Python fallback
        return np.array([_betainc(a, b, v) for v in x])


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    # numerical integration (Simpson) - accurate enough for S-curves
    n = 2000
    h = x / n
    s = 0.0
    for k in range(n + 1):
        t = k * h
        w = 1 if k in (0, n) else (4 if k % 2 else 2)
        if t <= 0:
            f = 0.0 if a > 1 else (1.0 if a == 1 else 0.0)
        else:
            f = t ** (a - 1) * (1 - t) ** (b - 1)
        s += w * f
    integral = s * h / 3
    bfun = math.exp(math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b))
    return integral / bfun


def s_curve_cum(cat: Category, n: int = N_MONTHS, shift: int = 0) -> np.ndarray:
    """Cumulative share of a category's spend (beta-distribution S-curve)."""
    t = np.arange(1, n + 1)
    x = (t - (cat.start + shift) + 1) / cat.duration
    return beta_cdf(x, cat.alpha, cat.beta)


def s_curve_increments(cat: Category, n: int = N_MONTHS, shift: int = 0) -> np.ndarray:
    """Monthly share of a category's spend; shift delays the start."""
    cum = s_curve_cum(cat, n, shift)
    return np.diff(np.concatenate([[0.0], cum]))


def _lagged(arr: np.ndarray, lag: int) -> np.ndarray:
    out = np.zeros_like(arr)
    if lag == 0:
        return arr.copy()
    out[lag:] = arr[:-lag]
    return out


def run(inp: Inputs, cost_curves: dict | None = None, extra_costs: np.ndarray | None = None,
        ld_amount: float = 0.0, completion_month: int | None = None,
        n: int = N_MONTHS) -> dict:
    """Runs the model. Monte Carlo passes adjusted cost_curves, extra unbudgeted
    costs (standby / overhead during stoppage), liquidated damages and a later
    completion month. With no arguments it is the Excel base case."""
    t = np.arange(1, n + 1)
    comp = completion_month or inp.duration
    dlp_end = comp + inp.dlp
    final_month = dlp_end + 1 + inp.collection_lag   # last cash event (retention collected)
    if final_month > n:
        raise ValueError("horizon too short")

    total_cost = inp.contract_value * (1 - inp.gross_margin)
    base_cost = total_cost / (1 + inp.contingency)

    curves = cost_curves or {c.name: s_curve_increments(c, n) for c in inp.categories}
    cat_cost = {c.name: base_cost * c.share * curves[c.name] for c in inp.categories}
    base_inc = sum(cat_cost.values())
    contingency = base_inc * inp.contingency
    cost_incurred = base_inc + contingency                  # budgeted cost
    extra = extra_costs if extra_costs is not None else np.zeros(n)

    # progress (cost-to-cost on budgeted cost) and billing
    progress_inc = cost_incurred / total_cost
    billing = inp.contract_value * progress_inc

    advance = np.zeros(n)
    advance[0] = inp.advance_pct * inp.contract_value
    recoup = np.zeros(n)
    bal = advance[0]
    for i in range(n):
        r = min(inp.recoup_pct * billing[i], bal)
        recoup[i] = r
        bal -= r
    retention = inp.retention_pct * billing
    ret_release = np.zeros(n)
    ret_total = retention.sum()
    ret_release[comp] += inp.retention_rel1 * ret_total            # month comp+1
    if dlp_end < n:
        ret_release[dlp_end] += (1 - inp.retention_rel1) * ret_total  # month dlp_end+1
    receivable = billing - recoup - retention + ret_release - ld_amount * (t == comp + 1)
    collections = _lagged(receivable, inp.collection_lag)

    # cost payments
    eq = cat_cost["Equipment & materials"]
    eq_po = np.zeros(n)
    eq_po[0] = inp.sup_po_adv * eq[: inp.sup_lead + 1].sum()
    eq_po[1: n - inp.sup_lead] = inp.sup_po_adv * eq[inp.sup_lead + 1:]
    eq_del = inp.sup_delivery * _lagged(eq, inp.sup_delivery_lag)
    eq_ret = np.zeros(n)
    eq_ret[comp] = inp.sup_retention * eq.sum()

    cons = cat_cost["Construction (subcontract & labour)"]
    cons_pay = (1 - inp.sub_retention) * _lagged(cons, inp.sub_lag)
    cons_ret = np.zeros(n)
    cons_ret[comp] = inp.sub_retention * cons.sum()

    other_pay = cat_cost["Engineering"] + cat_cost["Site overhead & indirects"] + contingency + extra
    cost_paid = eq_po + eq_del + eq_ret + cons_pay + cons_ret + other_pay

    # bonds
    apg_bal = advance[0] - np.cumsum(recoup)
    apg_open = np.concatenate([[advance[0]], apg_bal[:-1]])
    pb_bal = np.where(t <= dlp_end, inp.perf_bond_pct * inp.contract_value, 0.0)
    bond_cost = (apg_open + pb_bal) * inp.bond_fee / 12

    # tax on accounting profit, paid annually (month 13, 25, ...) and at the end
    profit = billing - cost_incurred - extra - bond_cost - ld_amount * (t == comp + 1)
    tax = np.zeros(n)
    for i, m in enumerate(t):
        if m > final_month:
            break
        if (m > 1 and (m - 1) % 12 == 0 and m < final_month) or m == final_month:
            a = 12 * ((m - 2) // 12) + 1
            b = m if m == final_month else m - 1
            tax[i] = inp.tax_rate * max(0.0, profit[a - 1: b].sum())

    fcf = collections + advance - cost_paid - bond_cost - tax
    cum = np.cumsum(fcf)

    k = inp.cost_of_capital
    r_m = (1 + k) ** (1 / 12) - 1
    df = 1 / (1 + r_m) ** t
    npv = float((fcf * df).sum())
    irr = _irr(fcf)

    # revolver
    debt = np.zeros(n); cash = np.zeros(n); interest = np.zeros(n); int_inc = np.zeros(n)
    d_prev = c_prev = 0.0
    for i in range(n):
        interest[i] = d_prev * inp.debt_rate / 12
        int_inc[i] = c_prev * inp.deposit_rate / 12
        b_ = c_prev - d_prev + fcf[i] - interest[i] + int_inc[i]
        debt[i] = max(0.0, -b_); cash[i] = max(0.0, b_)
        d_prev, c_prev = debt[i], cash[i]

    return dict(
        t=t, billing=billing, advance=advance, recoup=recoup, retention=retention,
        ret_release=ret_release, collections=collections, cost_incurred=cost_incurred,
        cost_paid=cost_paid, bond_cost=bond_cost, tax=tax, fcf=fcf, cum=cum,
        debt=debt, cash=cash, interest=interest, int_inc=int_inc,
        npv=npv, irr_annual=(1 + irr) ** 12 - 1 if irr is not None else None,
        peak_funding=float(max(0.0, -cum.min())), peak_month=int(t[cum.argmin()]),
        peak_debt=float(debt.max()), net_interest=float(interest.sum() - int_inc.sum()),
        total_cost=float(cost_incurred.sum() + extra.sum()),
        profit_pre_tax=float(profit.sum()), tax_total=float(tax.sum()),
        net_cash_after_financing=float(fcf.sum() - interest.sum() + int_inc.sum()),
        cost_of_capital=k,
    )


def _irr(cf: np.ndarray) -> float | None:
    """Monthly IRR by bisection; None when cash flows have no sign change."""
    if not (np.any(cf < 0) and np.any(cf > 0)):
        return None
    def npv(r):
        return float((cf / (1 + r) ** np.arange(1, len(cf) + 1)).sum())
    lo, hi = -0.99, 1.0
    f_lo, f_hi = npv(lo), npv(hi)
    if f_lo * f_hi > 0:
        return None
    for _ in range(200):
        mid = (lo + hi) / 2
        f = npv(mid)
        if f_lo * f <= 0:
            hi, f_hi = mid, f
        else:
            lo, f_lo = mid, f
    return (lo + hi) / 2


if __name__ == "__main__":
    r = run(Inputs())
    print(f"Cost of capital   : {r['cost_of_capital']:.2%}")
    print(f"NPV (USD m)       : {r['npv']/1e6:,.1f}")
    print(f"IRR (annual)      : {r['irr_annual']}")
    print(f"Peak funding (m)  : {r['peak_funding']/1e6:,.1f} in month {r['peak_month']}")
    print(f"Peak debt (m)     : {r['peak_debt']/1e6:,.1f}")
    print(f"Net interest (m)  : {r['net_interest']/1e6:,.1f}")
    print(f"Pre-tax profit (m): {r['profit_pre_tax']/1e6:,.1f}  tax {r['tax_total']/1e6:,.1f}")
    print(f"Sum FCF (m)       : {r['fcf'].sum()/1e6:,.1f}")
    print("cum FCF by month (m):", np.round(r['cum']/1e6, 1))
