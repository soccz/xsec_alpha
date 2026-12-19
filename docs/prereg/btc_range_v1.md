# BTC 4h range report v1 — pre-registration

Registered 2026-12-20 KST, **before the holdout is opened**. The commit containing
this file is the registration timestamp. Changes after that commit go in the
"Amendments" section at the bottom, dated, and never alter a criterion after its
result is known.

## 1. Question

Every 4 hours, can a BTCUSDT report give
1. a calibrated price range for the next 4h and 24h, and
2. a "stable zone" with long-at-the-bottom / short-at-the-top levels that make
   money after costs and funding?

Part 1 is a volatility forecast, which is usually feasible. Part 2 is a
direction bet: buy the low edge of the zone and sell the high edge, expecting a
return to the middle. It is shown live only if it passes §6 on the holdout.

## 2. Data

- **Bars:** Binance USDT-M perpetual BTCUSDT, closed 1h candles only, from public
  `/fapi/v1/klines`. Stored in `output/btc/market.sqlite`. Snapshot at
  registration: 61,072 bars from 2020-01-01 00:00 to 2026-12-19 15:00 UTC, no
  missing hours.
- **Funding:** Binance `/fapi/v1/fundingRate`, 7,635 rows. Used as a proxy for
  Bitget funding.
- **Live price:** Bitget BTCUSDT perpetual ticker, the venue the user trades.
  Bitget–Binance basis is ignored in the backtest.
- The shared xsec price DB is **not** used, because its anchor-hour bars are
  stored half-formed.

## 3. Split

| Segment | Period (UTC) | Use |
|---|---|---|
| Warm-up | 2020-01-01 – 2020-12-31 | model state only |
| In-sample | 2021-01-01 – 2025-06-30 | choose R1 vs R2 per horizon (the only tuning) |
| Holdout | 2025-07-01 – 2026-12-19 15:00 | opened **once**, after this commit |

Report times are every 4h at 00/04/08/12/16/20 UTC. The price at a report time
is the close of the last completed 1h bar. Every forecast uses only bars
closed before the report time.

## 4. Fixed models (no other tuning)

Let r be hourly log returns.

| Item | Definition |
|---|---|
| B0 baseline | σ from trailing 720h realized std of r, Gaussian quantiles |
| R1 EWMA-FHS | λ = 0.97 on r²; σ_h = √h·σ_1h |
| R2 HAR-FHS | regress log realized variance over the next h hours on log RV of the trailing 24h/168h/720h. Refit on expanding history at each month start; lognormal mean correction |
| FHS | standardized returns z = R_h/σ_h from the trailing 17,520h (2y; minimum 8,760h). Quantiles τ ∈ {0.10, 0.25, 0.50, 0.75, 0.90} are empirical quantiles of z |
| Selection | per horizon h ∈ {4, 24}, the candidate with the lower mean interval score (α = 0.5 and 0.2 averaged) on in-sample non-overlapping windows |
| ACI (live and backtest variant) | per (h, level), α_{t+1} = α_t + γ(α − err_t), γ = 0.005, applied to the quantile level used |

## 5. Zone and action rule

At report time t with price P:

- **Stable zone:** [L, U] = P·exp(q₀.₂₅, q₀.₇₅) of the **24h** forecast.
- **Center:** C = P·exp(q₀.₅₀) of the 24h forecast.
- **Long setup:**
  - Entry: a limit at L, live until t+4h. It triggers if a 1h low is ≤ L.
  - Target: C.
  - Stop: S = P·exp(q₀.₁₀) of the 24h forecast.
  - Time exit: close of the bar ending t+24h.
- **Short setup:** symmetric. Entry at U, target C, stop P·exp(q₀.₉₀).
- **Conservative fills:**
  - On the entry bar, a stop touch counts and a target touch is ignored.
  - On later bars, a bar touching both stop and target counts as the stop.
- **Costs:**
  - Fees and slippage: 0.15% round trip on notional.
  - Funding: the sum of funding rates at funding times inside the holding period, times the position sign (a long pays positive funding).
- **Independence:** the two sides are evaluated independently.

Secondary, descriptive only: the volume-profile value area (70% of trailing-168h
volume, 0.1% price bins). Compare the dwell rate of the next 24 hourly closes
inside it against an equal-width band centered at P. It is used live only if the
holdout dwell difference is > 0 with HAC t > 2.

## 6. Pass criteria (holdout, evaluated once)

**Range** (non-overlapping windows; 4h ≈ 3,200, 24h ≈ 535):

- **Coverage:** 80% band within [76%, 84%] and 50% band within [46%, 54%].
- **Skill:** mean interval score ≥ 5% better than B0, Diebold–Mariano HAC
  (Newey–West lag 6) p < 0.05.
- **Outcomes:**
  - Coverage passes → ranges are shown live.
  - Coverage fails but skill passes → ranges are shown labelled "보정 중"
    (calibrating), with ACI on.
  - Skill fails → B0 ranges are shown, labelled "기준선 수준" (baseline level).

**Action lines, per side:**

- n ≥ 50 trades.
- Mean net return > 0, with Newey–West (lag 6) t ≥ 2.3 over trades in time
  order. The threshold is Bonferroni-adjusted for 2 sides.
- Both halves of the holdout have mean net > 0.
- A side that fails is not shown live. The report then says "방향 제안 없음 (검증
  미통과)" (no direction suggestion, validation not passed).

## 7. Live self-improvement (registered now, runs after go-live)

1. **Grading:** every run grades matured forecasts and trades into an append-only
   ledger.
   - Range forecasts are scored by interval score and pinball loss.
   - Trades are scored by net return.
2. **ACI:** updates every run. This is the only automatic change to live output.
3. **Challengers:**
   - At most 2 run concurrently, in shadow only. They are logged in an
     `attempts` table with registration time.
   - A challenger is **proposed** (not promoted) when all of the following hold:
     - at least 90 non-overlapping 4h windows since its registration;
     - interval score at least 5% better;
     - DM HAC p below the Holm-adjusted α (0.05 across concurrent challengers).
   - Promotion only after the user approves.
4. **Futility on shown action lines:** if a shown side has ≥ 30 live trades with
   mean net < 0 and t < −1, it is auto-hidden and the user is notified.

## 8. Deadlines (also in docs/deadlines.json)

- `btc_range_v1_holdout`: open the holdout by 2026-12-21.
  - Default if missed: ranges only, B0, labelled baseline.
- `btc_range_v1_live_review`: 2027-01-20.
  - Review live coverage and interval score (~180 windows).
  - Default: keep the current shown set.

## Amendments

Both amendments were made on 2026-12-20, **before the holdout was opened**. Only
in-sample output had been seen.

1. **Same windows for model selection.** §4 selection compares candidates on the
   in-sample windows that *every* candidate covers.
   - Why: R2 has no forecasts in early 2021. HAR needs fitting history, and FHS
     then needs one year of standardized outcomes, which left R2 with 9,131
     windows against 9,852.
   - Effect: the choice is unchanged. R2 wins both horizons on common windows:
     4h interval score 0.03433 vs 0.03455; 24h 0.08974 vs 0.09172.
2. **No ACI in the pass tests.** §6 criteria are evaluated on the selected model
   **without** ACI. ACI coverage is reported as a descriptive secondary
   variant. Trades use the same no-ACI 24h quantiles.

**In-sample context, seen before the holdout and descriptive only.** The §5 rule
has no free parameter, so this cannot have tuned it.
- Long: 1,778 trades, mean net −0.165%, NW t −3.7.
- Short: 1,181 trades, mean net −0.201%, t −4.2.
- Gross is about 0 on both sides; costs decide the sign.
