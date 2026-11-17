# Research Decisions

Record choices here **before** looking at results (per [systematic-trading-research-plan.md](../systematic-trading-research-plan.md)).

## Prerequisite Decisions (Section 14)

| Decision | Choice | Notes / Rationale | Status |
| --- | --- | --- | --- |
| 1. Futures or ETFs | *TBD* | Plan assumes futures | Open |
| 2. Data vendor & budget | *TBD* | Needs per-contract history + 2nd contract for Stage 6 | Open |
| 3. Universe (8–15 markets) | *TBD* | Starting candidates: CL, NG, HO, GC, SI, HG, ZC, ZS, ZW, SB, KC | Open |
| 4. Risk target & leverage cap | *TBD* | Draft default: 10% annualized per-market target | Open |
| 5. Placeholder cost assumptions | *TBD* | Pessimistic per-market spread/commission/slippage | Open |
| 6. Locked test period dates | *TBD* | Draft default: `2023-01-01` onward (touched once at end of Stage 6) | Open |
| 7. Deep learning framework | *TBD* | PyTorch or TensorFlow (not needed until Stage 6) | Open |

## Stage 1 Data Rules

- **Roll rule:** *TBD* (e.g., fixed days before expiry or open-interest crossover)
- **Negative / near-zero prices (e.g., WTI April 2020):** *TBD*
- **History start target:** `2000-01-01` (or earliest clean vendor coverage)

## Stage 5 Pre-Registered ML Decision Rule

*To be finalized and committed in git before training any ML model in Stage 6.*

Adopt an ML variant only if all hold:
1. Paired bootstrap CI for net Sharpe improvement over baseline excludes zero.
2. Positive improvement in most test years and most markets (not driven by one outlier).
3. Survives 2x cost assumptions.
4. Holds on the locked test period, evaluated once.
