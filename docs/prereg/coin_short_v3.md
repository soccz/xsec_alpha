# Coin SHORT recommendations v3: sequential validation after the 2026-12-20 cutover

Registered 2026-12-20 KST, after the cutover and before the first counted window
(2026-12-20T05:00Z). The commit of this file is the registration timestamp.

## What changed versus v2

v2 is superseded by its own §4: a change of model, feature alignment or selection splits
the series. Its verdict file records SUPERSEDED with the windows counted so far. The cutover
changed four things:

1. **Price DB repaired in place** (2026-12-20 08:54 KST, integrity ok). 191,135 half-formed
   Upbit bars were replaced with complete bars, and 1,852,912 duplicate Binance rows were
   removed. Report: `output/diagnostics/cutover_20261219T235000Z.json`.
2. **Collector.** It re-fetches the newest 3 stored hours on every collection.
3. **Scoring bar.** Live scoring uses the last closed bar (`FEATURE_BAR=last_closed`) instead
   of the half-formed anchor bar.
   - The IC measurement contract becomes `absolute_open_lag1_anchors_closedbar_v1`.
   - Diagnostic on the same windows (frozen model, real Bitget quotes and funding): +0.07% vs
     +0.00%/window, paired t 0.4, not significant. This is a correctness fix, not evidence
     of an edge.
4. **Model.** Unchanged: the frozen 6h model, sha256 `65e1ed78c30ec41fa62b18fe760074d62b54c4ff2cfd17f3c63bdaff0683eb1c`,
   trained 2026-09-27.
   - Retraining on the repaired DB is pending the user's approval; auto mode blocked the model
     swap on 2026-12-20.
   - If a new model goes live, this v3 ends as SUPERSEDED at that signal and a v4 starts.
   - Weekly retraining stays `--dry-run`.

## Rules

Every rule of `docs/prereg/coin_short_v2.md` applies unchanged, including amendment 1
(cost 35 bp):

| Rule | Value |
|---|---|
| Primary metric | selected 5-coin Bitget basket; entry T+5min, exit T+6h+5min on 1m opens; minus 35 bp; plus funding received |
| Looks | n = 120, 240, 360, 480, 600 |
| Efficacy | t ≥ 2.5 at interim looks; t ≥ 2.0 at n = 600 |
| Futility | one-sided 90% upper bound < +0.10% |
| Outcomes and defaults | as v2 §5 |

- First counted window: 2026-12-20T05:00Z.
- Computed hourly by `scripts/coin_validation.py --version v3`.
- Outputs: `output/coin_validation_v3.json`, looks in `docs/prereg/coin_short_v3_looks.jsonl`,
  verdict in `docs/prereg/coin_short_v3_verdict.json`.
- Deadline: `coin_short_v3_final` (2027-06-30) in `docs/deadlines.json`.

## Context recorded before any v3 window

Same basket construction on Bitget quotes, frozen model, 30 days to 12-18:
- −0.79%/window after cost (t −2.4);
- −1.09% including funding (t −3.3).

Most of the gap to zero is funding paid by shorts, about 0.2–0.3 pp per 6h window. A design
that conditions on funding or hedges with BTC is a separate hypothesis and needs its own
registration.

## Amendments

1. **Procedure-level validation** (2026-12-20 ~09:45 KST, before any v3 window; the first
   window is 05:00Z, user decision "이대로 가자"). This replaces §"What changed" item 4.
   - **Problem fixed:** a single model frozen for up to 150 days goes stale in this market.
     v3 therefore tests the **operating procedure**, not one fitted model.
   - **Procedure:**
     - Weekly retraining of the 6h model by `scripts/retrain_pipeline.py --horizons 6 --min-delta 0`
       on the repaired price DB.
     - Promotion only when the new model's holdout IC is at least the incumbent's, and the
       release validation passes.
     - Scheduled by the user timer `xsec-retrain-weekly.timer`, Sundays 20:40 UTC.
   - **Initial model:** `f71c2e0437c80f95988db8efe584d50e7c11da219558cd2a9d90dd846b08ceb7`,
     promoted 2026-12-20T00:41Z by that command. Pipeline holdout IC was 0.1144 vs the
     incumbent's 0.0876. That holdout scores the anchor bar with no gap to entry, so it
     overstates live skill.
   - **Model changes do not split the series.** A model change made by this procedure keeps
     the series going. Every window carries the live `model_sha256` (from the
     recommendations CSV), and results are also reported per model version (descriptive).
   - **Changes that do supersede v3:** the feature set, `FEATURE_BAR`, the selection rule,
     costs, the retraining rule itself (horizon, gate, schedule), or any manual or `--force`
     promotion outside the schedule.
