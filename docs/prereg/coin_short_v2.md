# Coin SHORT recommendations v2 — sequential validation at the traded venue

Registered 2026-12-20 KST, **before** any result of `scripts/diagnose_entry_timing.py` was
read and before any window counted here exists. The registration timestamp is the commit
of this file. Later changes go under "Amendments" and never change a rule whose outcome is
already known.

## 1. Why a new test

- **The Sept 60-window trial was inconclusive.** Its 95% CI was [−0.24, +1.32] pp.
- **The Upbit-price ledger overstates results at the venue the user trades.**
  - Ledger 30-day figure shown in Telegram: +0.68%/window.
  - Bitget quotes over 158 windows: +0.13%/window, t 0.5.
  - Bitget quotes over the last 30 days: −0.77%/window.
- **A 60-window test has no power here.** Per-window sd is about 2.8%. With 60 windows
  only effects of about 1%/window are detectable.

## 2. Primary metric (one value per 6h signal window)

For each signal time T in 05/11/17/23 UTC:

- **Coins:** the 5 SHORT rows in `output/recommendations_<T>.csv` that have a Bitget
  symbol (`selected`, as the user sees them).
- **Entry:** open of the Bitget USDT-M 1m candle at T+5min. This is when the Telegram
  report arrives.
- **Exit:** open of the 1m candle at T+6h+5min.
- **Coin return:** short gross minus 22 bp round trip, plus funding received while short.
  Funding is the sum of Bitget settlement rates in (entry, exit], from
  `output/research/bitget_funding/funding.sqlite`.
- **Window value:** x_T = equal-weight mean of the 5 coin returns.
- **Excluded windows:** a window is excluded only if a candle or funding record is
  unavailable after 48 h. The reason is logged; coins are never substituted.
- **Secondary metrics, reported and not tested:**
  - the actionable-rows-only basket;
  - audit timing (T+1h → T+7h);
  - BTC-hedged spread (long BTCUSDT, same notional, 12 bp, funding paid).

## 3. Hypothesis, looks and boundaries

| Item | Rule |
|---|---|
| Hypothesis | H1: mean x > 0 |
| Effect of interest | +0.30%/window |
| Planned maximum | n = 600 windows (≈150 days at 4/day; ≈80% power at sd 2.9%) |
| Looks | n = 120, 240, 360, 480, 600 |
| Statistic | Newey–West t (lag 2) |
| Efficacy | at n < 600, t ≥ 2.5 → **PASS**; at n = 600, t ≥ 2.0 → **PASS** |
| Futility | at any look, mean + 1.2816·SE_NW < +0.10% → **FUTILE**. The one-sided 90% upper bound is below an economically meaningful edge |
| Otherwise | continue. At n = 600 with neither boundary crossed → **INCONCLUSIVE** |

The boundaries are a conservative Pocock/O'Brien–Fleming-style compromise. The overall
one-sided α is about 0.05 or below. This is stated as approximate.

## 4. Scope

- **Applies to:** the live 6h model, whatever its sha256.
- **If the live model, feature alignment or selection rule changes:**
  - the series is split at that signal;
  - this test ends as INCONCLUSIVE (superseded) with the counts so far;
  - a v3 registration starts from zero.
  No pooling across models.
- **Not affected:** the Telegram report, IC gate and pilot are unchanged by this test.

## 5. Outcomes and defaults

| Outcome | What happens |
|---|---|
| PASS | report it. Any change in size or automation is a separate user decision |
| FUTILE | notify the user. Add a DECISIONS.md item. Telegram keeps sending recommendations labelled "연구 프로브 · 비용 후 우위 없음 (v2 FUTILE)" |
| INCONCLUSIVE | same label, plus a registered decision on whether to continue |

Under FUTILE and INCONCLUSIVE, switching to watch-only stays the user's decision; the user
trades manually and decides.

## 6. Mechanics

- **Computation:** `scripts/coin_validation.py` computes the series from public Bitget
  candles and the funding DB, daily and idempotently. It writes
  `output/coin_validation_v2.json`.
- **Bookkeeping:** looks are evaluated when n first reaches each threshold. The result
  of each look is appended to `docs/prereg/coin_short_v2_looks.jsonl`.
- **Deadline:** `coin_short_v2_final`, 2027-06-30, is in `docs/deadlines.json`.
  - Default if the test was not run: INCONCLUSIVE, label as above.

## Amendments

(none)
