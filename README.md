# Path-Dependent Volatility

Code accompanying the master's thesis *Path Dependent Volatility* (Department of Mathematical Sciences, University of Copenhagen, 2026).

The repository implements Trust-Region Variable Projection estimation for discrete-time Path-Dependent Volatility (PDV) models across six memory kernels (`PL`, `TSPL`, `1exp`, `2exp`, `3exp`, `gamma`), static and rolling-$\beta$ extensions for S&P 500 implied (VIX) and next-day realized volatility, and Monte Carlo option pricing for the continuous-time four-factor Markovian `2exp` PDV SDE.

## Setup

Python 3.10+ is recommended. Install dependencies with:

```bash
pip install -r requirements.txt
```

All scripts download daily S&P 500 (`^GSPC`) and VIX (`^VIX`) data directly from Yahoo Finance via `yfinance`.

## Repository Layout

### Core Estimator Modules

| File | Description |
| :--- | :--- |
| `Mixmethods.py` | Baseline six-kernel Trust-Region Variable Projection estimator (`TRVarProVolEstimator`). |
| `Mixmethods_wf.py` | Warm-started walk-forward variant (`TRVarProVolEstimatorWF`). |
| `log_mixmethods.py` | Unified `BaselinePDVEstimator`, `SplitTrendPDVEstimator`, and `LogLinearPDVEstimator` classes with causal rolling-$\beta$ calibration and plotting utilities. |

### Experiments and Figures

| Script | Thesis Output |
| :--- | :--- |
| `eval_baseline.py` | Tables 1–3 (2019–2022 replication, 2023–2026 out-of-sample, and 2019–2026 extended splits). |
| `plot_vix_timeseries.py` | Figure 2(A) (2019–2022 `2exp` VIX prediction time series). |
| `plot_vix_scatter.py` | Figure 2(B)–(C) (train and test predicted vs. true VIX scatter plots). |
| `plot_vix_diagnostics.py` | Figure 3 (6-panel VIX feature and ratio-residual diagnostics). |
| `eval_diagnostics.py` | Figure 1, Table 4, Appendix A (Table 13 and Split-Trend weights), and Appendix B (Figure 12 and Table 14). |
| `eval_time_consistency.py` | Figures 4, 7, 8, and Table 9 (10Y train / 2Y test rolling time-consistency, 2008–2026). |
| `eval_walkforward.py` | Tables 5–6 and Figure 5 (expanding and 10Y rolling walk-forward retraining). |
| `eval_vix_extensions.py` | Tables 7–8 and Figure 6 (Baseline, Split-Trend, and Log-Linear VIX evaluation, static and rolling-$\beta$). |
| `eval_rv.py` | Figures 9–10 and Table 10 (next-day overnight-adjusted Garman–Klass realized volatility vs. GJR-GARCH(1,1)). |
| `sim_pdv_smile.py` | Tables 11–12 and Figure 11 (continuous-time four-factor `2exp` SDE calibration and Monte Carlo implied volatility smiles). |
| `eval_rv_cc.py` | Appendix C (Tables 15–16 and Figure 13: raw close-to-close realized volatility robustness check). |

## Running Scripts

Run any experiment directly from the repository root, for example:

```bash
python eval_baseline.py
python eval_vix_extensions.py
python sim_pdv_smile.py
```

Note that `eval_time_consistency.py` (220 rolling windows across 4 kernels) and `sim_pdv_smile.py` (100,000 antithetic paths per regime) take several minutes to run.
