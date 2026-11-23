# CUAD-STLF: Journal Publication Readiness Assessment (v2)

> [!WARNING]
> **Historical (June 2026), superseded.** The paper now targets MDPI *Energies*, and the
> items this document lists as open have been done since: the independent baselines,
> the leakage audit, the stub flag, the per-region directories, bootstrap CIs and cost
> per member. For the current state, see "Status" in the root `README.md` and
> `code/README.md`.

> **Updated after Phase 1 critical fixes — 2026-06-25**
>
> **Journals under review:**
> - **Journal 1 — Applied Energy (Elsevier)** · IF ~11.0
> - **Journal 4 — IEEE Trans. Smart Grid** · IF ~9.6

---

## What Changed Since v1

> [!TIP]
> All 5 Phase 1 critical issues identified in the original audit have been resolved. Tests pass (5/5 agent tests ✅, full suite running).

| Fix | Before | After |
|---|---|---|
| **Multi-step forecasting** | `_multi_step()` — naïve linear slope extrapolation | `_recursive_multi_step()` — proper autoregressive loop with lag/rolling/calendar feature updates at each step |
| **Test evaluation** | `head(horizon)` — single 24-point window | `rolling_origin_eval()` — strides across full test set (`eval_roll_step=24h`) producing hundreds of evaluation pairs |
| **Random seeds** | None | `PANELCAST_SEED=42` propagated to numpy, Python random, torch, sklearn, lgb, xgb via `set_global_seeds()` |
| **Calibration loop** | O(N²) re-training at every cal step | Train-once / predict-across-cal design via `_train_panel_once()` + `_calibrate_panel()` |
| **`pandas` import** | Missing in `metrics.py` | Fixed |
| **LightGBM segfault** | Multi-threading crash on macOS | `n_jobs=1` + explicit `random_state` in both LightGBM and Quantile agents |

### Files Modified

| File | Change |
|---|---|
| [base.py](file:///Users/kavachshah/Downloads/degrees/PROJ__NLP/energy-load-forecasting/code/src/cuad/agents/base.py) | `_recursive_multi_step()` with lag buffer, rolling stats, calendar advancement |
| [ridge.py](file:///Users/kavachshah/Downloads/degrees/PROJ__NLP/energy-load-forecasting/code/src/cuad/agents/ridge.py) | Uses `_recursive_multi_step` via `_predict_row()` |
| [lightgbm_agent.py](file:///Users/kavachshah/Downloads/degrees/PROJ__NLP/energy-load-forecasting/code/src/cuad/agents/lightgbm_agent.py) | Uses `_recursive_multi_step` for point + quantiles; `n_jobs=1` |
| [xgboost_agent.py](file:///Users/kavachshah/Downloads/degrees/PROJ__NLP/energy-load-forecasting/code/src/cuad/agents/xgboost_agent.py) | Uses `_recursive_multi_step` |
| [quantile_agent.py](file:///Users/kavachshah/Downloads/degrees/PROJ__NLP/energy-load-forecasting/code/src/cuad/agents/quantile_agent.py) | Uses `_recursive_multi_step` for median + low/high quantiles; `n_jobs=1` |
| [tools.py](file:///Users/kavachshah/Downloads/degrees/PROJ__NLP/energy-load-forecasting/code/src/cuad/agents/tools.py) | `set_global_seeds()` called before every fit |
| [baselines.py](file:///Users/kavachshah/Downloads/degrees/PROJ__NLP/energy-load-forecasting/code/src/cuad/eval/baselines.py) | Full rewrite: `rolling_origin_eval()`, `_train_panel_once()`, `_calibrate_panel()`, corrected `cuad_interval()` |
| [settings.py](file:///Users/kavachshah/Downloads/degrees/PROJ__NLP/energy-load-forecasting/code/src/cuad/config/settings.py) | Added `seed` and `eval_roll_step` fields |
| [metrics.py](file:///Users/kavachshah/Downloads/degrees/PROJ__NLP/energy-load-forecasting/code/src/cuad/eval/metrics.py) | Added `import pandas as pd` |

---

## Updated Scorecard

| Criterion | v1 Status | v2 Status | Applied Energy (J1) | IEEE TSG (J4) |
|---|---|---|---|---|
| **Multi-step forecasting** | ❌ Linear slope | ✅ Recursive autoregressive | Done | Done |
| **Multi-horizon evaluation** | ❌ Single window | ✅ Rolling-origin (configurable stride) | Done | Done |
| **Walk-forward test evaluation** | ❌ 24 data points | ✅ Hundreds of evaluation pairs | Done | Done |
| **Reproducibility (seeds)** | ❌ None | ✅ Global seed propagation | Done | Done |
| **Calibration pipeline** | ❌ O(N²) re-train | ✅ Train-once / predict-cal | Done | Done |
| **pandas import bug** | ❌ Runtime crash | ✅ Fixed | Done | Done |
| **Baseline comparisons** | ⚠️ Panel subsets only | ⚠️ **Still panel subsets** | Must add independent | Must add independent |
| **Statistical significance** | ✅ DM-test (HLN) | ✅ Unchanged | Adequate | Adequate |
| **Conformal calibration** | ✅ Split/two-sided/ACI | ✅ Now correctly calibrated | Strong | Strong |
| **Ablation studies** | ✅ Agent LOO + mode | ✅ Unchanged | Good | Good |
| **Multi-region generalisability** | ⚠️ Shared output dirs | ⚠️ **Still shared dirs** | Must fix | Must fix |
| **Real data validation** | ⚠️ Falls back to synthetic | ⚠️ **Still synthetic** | Must validate | Must validate |
| **Leakage audit** | ⚠️ Cosmetic checks only | ⚠️ **Still cosmetic** | Must strengthen | Must strengthen |
| **Foundation TS stub** | ⚠️ Silent stub fallback | ⚠️ **Still silent** | Must guard | Must guard |
| **Test suite** | ❌ 3 smoke tests | ⚠️ 40 tests but needs expansion | Should expand | Should expand |
| **Energy Score seeded** | ❌ `np.random.uniform` unseeded | ⚠️ **Global seed now set**, but `energy_score()` itself doesn't use rng param | Minor | Minor |
| **Grid-ops metrics** | ✅ Reserve margin + DR | ✅ Unchanged | Bonus for J1 | Less relevant |
| **Plots/Figures** | ✅ Reliability diagram | ✅ Unchanged | Good | Good |
| **`runner.py` cuad_panelcast** | — | ⚠️ Still has `head()` in pipeline mode branch (L24-43) | Should fix | Should fix |

---

## Remaining Phase 1 Issues (Validation & Major Improvements)

> [!NOTE]
> The project is now structured into 3 overall phases. The items below represent the remaining work to validate **Phase 1 (Core Forecasting Engine)**.

### Phase 1: Major Improvements (Reviewer Expectations)

#### 1. Independent Baselines — HIGH PRIORITY

> [!IMPORTANT]
> Both journals require comparisons against **genuinely external methods**, not subsets of your own panel.

Current "baselines" (`lightgbm_only`, `constant_width`, `quantile`) are all derived from CUAD's own agents. Reviewers will flag this immediately.

**Add:** Prophet, ETS (statsmodels), and ideally N-BEATS or a vanilla Transformer as genuinely independent comparisons.

---

#### 2. Leakage Audit — MEDIUM PRIORITY

[leakage_audit.py](file:///Users/kavachshah/Downloads/degrees/PROJ__NLP/energy-load-forecasting/code/src/cuad/data/leakage_audit.py) only checks:
- Column naming patterns
- All-null columns

It does **not** verify that `shift(1)` was actually applied. A proper audit should:
- Compute `corr(load_lag_1, load_mw.shift(1))` ≈ 1.0
- Verify no row has `load_lag_1 == load_mw` (direct leakage)
- Cross-check rolling window computations

---

#### 3. Foundation TS Stub Guard — MEDIUM PRIORITY

[foundation_ts.py L66-68](file:///Users/kavachshah/Downloads/degrees/PROJ__NLP/energy-load-forecasting/code/src/cuad/agents/foundation_ts.py#L66-L68) silently falls back to a hardcoded decay curve when Chronos isn't installed:

```python
y_hat = [y1 * hour_factor * (1 - 0.01 * h) for h in range(horizon)]
```

If this runs in your published benchmark, the "foundation model" agent is contributing garbage to the ensemble disagreement signal. **Must either:** (a) raise an error if Chronos isn't available during benchmark mode, or (b) mark the agent output with a `stub=True` flag and exclude it from panel aggregation.

---

#### 4. Multi-Region Output Isolation — MEDIUM PRIORITY

[run_multiregion.py L41-44](file:///Users/kavachshah/Downloads/degrees/PROJ__NLP/energy-load-forecasting/code/scripts/run_multiregion.py#L41-L44) deletes and rebuilds `features.parquet` for each region in the **same directory**. Only the last region's data survives. Fix: use per-region subdirectories (`data/processed/{region}/`).

---

#### 5. `runner.py` Pipeline Mode — LOW-MEDIUM PRIORITY

The `cuad_panelcast` branch in [runner.py L24-43](file:///Users/kavachshah/Downloads/degrees/PROJ__NLP/energy-load-forecasting/code/src/cuad/eval/runner.py#L24-L43) still uses `head()` for a single-window evaluation. This path isn't used in the benchmark, but if referenced in the paper it would be a problem. Should be updated or removed.

---

### Phase 1: Polish (Strengthen Paper)

| # | Task | Effort | Impact |
|---|---|---|---|
| 1 | **Expand test suite** — unit + integration tests for rolling eval, conformal, recursive predict | 1-2 days | Medium |
| 2 | **Bootstrap CIs on metrics** — report MAPE ± 95% CI, PICP ± CI | 0.5 day | Medium |
| 3 | **Computation time table** — wall-clock comparison across agents/horizons | 0.5 day | Low-Med |
| 4 | **Sensitivity analysis** — alpha, panel size, cal set size, eval_roll_step | 1 day | Medium |
| 5 | **Run on real data** — ISO-NE/EIA credentials, validate with real load series | 1-2 days | High |

---

---

## Phase 2 (Carbon/Cost-Aware Scheduler) Readiness

Phase 2 will be built directly in this codebase (the `grid-shift` repo idea has been retired). This phase is critical for the paper's novelty and impact, particularly for Applied Energy.

### Requirements for Publication:
1. **Carbon Intensity Calculator**: Robust mapping of ISO-NE/EIA fuel mix to emission factors (gCO₂/kWh).
2. **Greedy Scheduler**: A baseline algorithm to pack deferrable workloads into low-carbon slots before deadlines.
3. **Simulation Harness**: A historical simulation showing naive FIFO vs. Carbon-Aware scheduling.
4. **Uncertainty Integration**: Proving that the CUAD-STLF calibrated intervals (Phase 1) improve scheduling reliability and reduce constraint violations compared to relying only on point forecasts.

---

## Updated Bottom Line

> [!IMPORTANT]
> **Readiness has improved significantly:**
> - **Journal 4 (IEEE TSG):** ~75% ready (was ~60%). The scientific methodology is now sound. The main gap is independent external baselines — add Prophet + ETS + one neural baseline and you're competitive.
> - **Journal 1 (Applied Energy):** ~55% ready (was ~45%). Same baseline gap, plus needs stronger energy-domain framing.
>
> **Estimated time to J4 submission-ready for Phase 1:** ~3-4 days of focused work (Phase 1 validation items 1-4). Phase 2 implementation will require an additional timeline.

### Priority Order for Next Steps (Phase 1)

1. 🔴 **Add independent baselines** (Prophet, ETS, N-BEATS) — 2-3 days
2. 🟡 **Guard Foundation TS stub** — 2 hours
3. 🟡 **Strengthen leakage audit** — 0.5 day
4. 🟡 **Fix multi-region isolation** — 0.5 day
5. 🟢 **Run on real data + sensitivity analysis** — 1-2 days
