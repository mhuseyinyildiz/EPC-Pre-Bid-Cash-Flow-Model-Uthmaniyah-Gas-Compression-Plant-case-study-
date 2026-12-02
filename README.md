# EPC Pre-Bid Cash Flow Model — Uthmaniyah Gas Compression Plant (case study)

A contractor-side pre-bid model for a ~USD 1.24bn, 42-month onshore EPC contract
(Saudi Aramco, Uthmaniyah Gas Compression Plant, awarded June 2026).
Built in **Excel (fully formula-driven)** and replicated in **Python**, with a
**10,000-iteration Monte Carlo** on schedule and geopolitical risk.

> Only the contract value (MEED estimate) and duration are public.
> All other inputs are documented industry assumptions — see the `Inputs` sheet.

## What the model does

| Block | Logic |
|---|---|
| Cost | Base cost split into engineering, equipment, construction, site overhead; each spread with a beta-distribution **S-curve**; contingency on top |
| Revenue | Cost-to-cost progress → monthly progress billing |
| Client cash | 10% advance (recovered pro rata), 10% retention (50% at completion, 50% after the defects liability period), 1-month collection lag |
| Cost payments | Supplier PO advances (20%, 6 months ahead), payment on delivery, subcontractor lag and retention |
| Bonds | Advance payment guarantee (declines with recovery) + 10% performance bond, 1% p.a. commission |
| Tax | 20% Saudi corporate tax, paid annually |
| Valuation | Unlevered FCF discounted at USD CAPM: Rf 5.0% + β 0.92 × ERP 4.23% + Saudi CRP 0.78% = **9.67%** |
| Treasury | Revolving facility (SOFR + 2.5%) sized to the cash gap; deposit income on surplus |
| Checks | Billing = contract, advance fully recovered, retention released, cash = cost, debt repaid |

## Key results (base case)

- NPV **USD 81.5m**, profit before tax USD 116.3m
- IRR **not meaningful**: the client's advance funds the project from day 1
  (cash flows are positive before costs are paid) — NPV and peak funding are the right metrics
- Peak funding need USD 29.4m in **month 43**: at completion the contractor pays
  supplier and subcontractor retention before collecting the client's retention

## Monte Carlo (10,000 runs)

Risks are modelled **in the cash flows, not in the discount rate** (avoids double counting country risk):

1. **Supplier delay** (contractor risk) → liquidated damages (1%/month, cap 10%) + extra overhead
2. **Site stoppage** (war / force majeure, 25% probability) → time extension, no LD,
   but standby costs, continuing overhead and equipment cost escalation

| | Result |
|---|---|
| Mean NPV | USD 60.3m (base 81.5m) |
| NPV P5 / P50 / P95 | 28.3 / 61.5 / 81.6m |
| Probability of a loss | 0.3% |
| Peak funding P95 | USD 75.8m (base 29.4m) |
| Completion P50 / P95 | month 44 / 50 |

Insight: the risks barely threaten profitability, but the **funding need can more than
double** — a treasury / bonding-line question, not a margin question.

## Files

| File | Content |
|---|---|
| `EPC_PreBid_Model_Uthmaniyah.xlsx` | Summary, Inputs, monthly Model, Sensitivity, MonteCarlo, Checks |
| `epc_model.py` | Python replica of the Excel model (identical NPV) |
| `monte_carlo.py` | Risk simulation; writes `mc_summary.json` |

```bash
pip install -r requirements.txt
python epc_model.py      # base case
python monte_carlo.py    # 10,000 iterations
```

## Sources
- MEED, *Aramco awards contract for Uthmaniyah gas compression project* (June 2026) — contract value estimate
- Saipem press release via Zawya / Offshore Technology (June 2026) — scope, ~42 months, Saipem share ~EUR 900m
- Damodaran Online, country risk premiums and industry betas (January 2026)
- US 10-year Treasury yield (Morningstar / Dow Jones, November 2026); SOFR (FRED, November 2026)

"Illustrative case study based on public information; not affiliated with Saipem or Aramco."
