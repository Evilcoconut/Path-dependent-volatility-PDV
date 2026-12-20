import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize
from sklearn.metrics import r2_score

from log_mixmethods import KERNELS, MODEL_FAMILIES


def _rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def download_spx_ohlc(start='1996-01-01', end='2026-05-15'):
    df = yf.download('^GSPC', start=start, end=end, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    ohlc = df[['Open', 'High', 'Low', 'Close']].copy().dropna()
    bad = (ohlc['Open'] <= 0) | (ohlc['High'] <= 0) | (ohlc['Low'] <= 0) | (ohlc['High'] < ohlc['Low'])
    if bad.any():
        warnings.warn(f'Replaced {int(bad.sum())} malformed OHLC rows with Close.')
        for col in ('Open', 'High', 'Low'):
            ohlc.loc[bad, col] = ohlc.loc[bad, 'Close']
    return ohlc


def compute_daily_rv_proxies(ohlc):
    O, H, L, C = ohlc['Open'], ohlc['High'], ohlc['Low'], ohlc['Close']
    log_hl = np.log(H / L)
    log_co = np.log(C / O)
    log_oc = np.log(O / C.shift(1))

    var_intraday = np.maximum(0.5 * (log_hl ** 2) - (2.0 * np.log(2.0) - 1.0) * (log_co ** 2), 0.0)
    var_gk_tot = (log_oc ** 2) + var_intraday

    out = pd.DataFrame(index=ohlc.index)
    out['ret_simple'] = C.pct_change()
    out['var_gk_tot'] = var_gk_tot
    out['rv_gk_tot'] = np.maximum(100.0 * np.sqrt(252.0 * var_gk_tot), 0.1)
    return out


def predict_rolling_causal_nextday(model, X_all, y_all, test_start_idx,
                                   lookback=126, recal_step=5, recency_decay=1.5,
                                   prior_strength=0.05, update_smearing=False):
    D_all = model._build_design(X_all)
    y_all_target = model._transform_target(y_all)

    n_test = len(y_all) - test_start_idx
    eye_k = model.tol * np.eye(model._n_design_cols)
    oos_preds = np.empty(n_test)
    rolling_betas = []

    for start_idx in range(0, n_test, recal_step):
        end_idx = min(start_idx + recal_step, n_test)
        hist_end = test_start_idx + start_idx
        hist_start = max(0, hist_end - lookback)

        D_rec = D_all[hist_start:hist_end]
        y_rec = y_all_target[hist_start:hist_end]
        L_curr = len(y_rec)

        if recency_decay > 0.0:
            ages = np.arange(L_curr - 1, -1, -1, dtype=float)
            w = np.exp(-recency_decay * ages / float(lookback))
            w /= np.mean(w)
        else:
            w = np.ones(L_curr, dtype=float)

        DtW = D_rec.T * w
        G = DtW @ D_rec
        rhs = DtW @ y_rec
        P = model._build_rolling_prior(G, L_curr, prior_strength)
        beta_local = np.linalg.solve(G + P + eye_k, rhs + P @ model.beta_)

        smear_local = model._local_smearing(D_rec, y_rec, w, beta_local, update_smearing)
        D_block = D_all[test_start_idx + start_idx:test_start_idx + end_idx]
        oos_preds[start_idx:end_idx] = model._predict_from_design(D_block, beta=beta_local, smearing=smear_local)
        rolling_betas.append(beta_local)

    model.rolling_betas_rv_ = np.asarray(rolling_betas)
    return oos_preds


def fit_predict_gjr_garch(ret_series, train_dates, test_dates):
    ret_pct = (100.0 * ret_series.dropna()).copy()
    r_tr = ret_pct.loc[:train_dates[-1]].values
    mu = float(np.mean(r_tr))
    eps_tr = r_tr - mu
    var0 = float(np.var(eps_tr))

    def _filter_var(params, eps_arr):
        omega, alpha, gamma, beta = params
        T = len(eps_arr)
        s2 = np.empty(T)
        s2[0] = var0
        for t in range(1, T):
            e_prev = eps_arr[t - 1]
            s2[t] = omega + (alpha + (gamma if e_prev < 0.0 else 0.0)) * (e_prev ** 2) + beta * s2[t - 1]
        return s2

    def _neg_loglik(params):
        omega, alpha, gamma, beta = params
        if omega <= 0 or alpha < 0 or gamma < 0 or beta < 0 or (alpha + 0.5 * gamma + beta) >= 0.9995:
            return 1e12
        s2 = _filter_var(params, eps_tr)
        if np.any(s2 <= 1e-12) or not np.all(np.isfinite(s2)):
            return 1e12
        return 0.5 * float(np.sum(np.log(s2) + (eps_tr ** 2) / s2))

    x0 = np.array([0.02 * var0, 0.02, 0.12, 0.88])
    bounds = [(1e-7, 10.0), (0.0, 0.5), (0.0, 0.6), (0.0, 0.999)]
    cons = {'type': 'ineq', 'fun': lambda p: 0.999 - (p[1] + 0.5 * p[2] + p[3])}

    res = minimize(_neg_loglik, x0, method='SLSQP', bounds=bounds, constraints=cons,
                   options={'maxiter': 500, 'ftol': 1e-9})
    omega, alpha, gamma, beta = res.x

    eps_full = ret_pct.values - mu
    s2_full = _filter_var(res.x, eps_full)
    ind_full = (eps_full < 0.0).astype(float)
    v_step1 = omega + (alpha + gamma * ind_full) * (eps_full ** 2) + beta * s2_full

    vol_forecast = pd.Series(np.sqrt(252.0 * np.maximum(v_step1, 1e-8)), index=ret_pct.index)
    params_dict = {
        'mu': mu, 'omega': omega, 'alpha': alpha, 'gamma': gamma,
        'beta': beta, 'persistence': alpha + 0.5 * gamma + beta,
    }
    return vol_forecast.loc[train_dates].values, vol_forecast.loc[test_dates].values, params_dict


def run_rv_experiment(proxy_df, max_lags=1000, train_end='2022-12-31', test_start='2023-01-01',
                      kernels_subset=None, lookback=126, recal_step=5,
                      recency_decay=1.5, prior_strength=0.05):
    target_s = proxy_df['rv_gk_tot'].shift(-1).rename('target')
    ret_s = proxy_df['ret_simple']

    lagged = pd.concat([ret_s.shift(i) for i in range(max_lags)], axis=1)
    combined = pd.concat([lagged, target_s], axis=1).dropna()

    train_end_idx = int(np.sum(combined.index <= pd.Timestamp(train_end)))
    test_start_idx = int(np.argmax(combined.index >= pd.Timestamp(test_start)))

    X_all = combined.iloc[:, :max_lags].values
    y_all = combined['target'].values
    dates_all = combined.index

    X_train, y_train = X_all[:train_end_idx], y_all[:train_end_idx]
    X_test, y_test = X_all[test_start_idx:], y_all[test_start_idx:]
    train_dates, test_dates = dates_all[:train_end_idx], dates_all[test_start_idx:]

    active_kernels = KERNELS if kernels_subset is None else [
        (k, lbl) for k, lbl in KERNELS if lbl in kernels_subset or k in kernels_subset
    ]

    records = []
    oos_predictions = {}
    fitted_models = {}

    for k_key, k_label in active_kernels:
        for fam_name, cls in MODEL_FAMILIES:
            model = cls(kernel_type=k_key).fit(X_train, y_train)
            fitted_models[(fam_name, k_label)] = model

            pred_tr = model.predict(X_train)
            pred_te_st = model.predict(X_test)
            pred_te_rb = predict_rolling_causal_nextday(
                model, X_all, y_all, test_start_idx=test_start_idx,
                lookback=lookback, recal_step=recal_step,
                recency_decay=recency_decay, prior_strength=prior_strength,
            )

            for mode_lbl, pred_te in [(f'{fam_name} (Static)', pred_te_st), (f'{fam_name} + Roll-β', pred_te_rb)]:
                oos_predictions[(mode_lbl, k_label)] = pred_te
                records.append({
                    'Kernel': k_label,
                    'Family': fam_name,
                    'Variant': mode_lbl,
                    'Train-RMSE': _rmse(y_train, pred_tr),
                    'Test-RMSE': _rmse(y_test, pred_te),
                    'Train-R2': float(r2_score(y_train, pred_tr)),
                    'Test-R2': float(r2_score(y_test, pred_te)),
                })

    garch_tr, garch_te, garch_params = fit_predict_gjr_garch(proxy_df['ret_simple'], train_dates, test_dates)
    bench_df = pd.DataFrame([{
        'Model': 'GJR-GARCH(1,1)',
        'Train-RMSE': _rmse(y_train, garch_tr),
        'Test-RMSE': _rmse(y_test, garch_te),
        'Train-R2': float(r2_score(y_train, garch_tr)),
        'Test-R2': float(r2_score(y_test, garch_te)),
    }])

    return {
        'pdv_df': pd.DataFrame(records),
        'bench_df': bench_df,
        'oos_predictions': oos_predictions,
        'bench_preds': {'GJR-GARCH(1,1)': garch_te},
        'y_test': y_test,
        'test_dates': test_dates,
        'garch_params': garch_params,
        'fitted_models': fitted_models,
    }


def plot_rv_model_comparison(pdv_df, bench_df, save_path=None):
    kernel_labels = [lbl for _, lbl in KERNELS if lbl in pdv_df['Kernel'].unique()]
    variants = [
        'Baseline (Static)', 'Split-Trend (Static)', 'Log-Linear (Static)',
        'Baseline + Roll-β', 'Split-Trend + Roll-β', 'Log-Linear + Roll-β',
    ]
    colors = {
        'Baseline (Static)': '#f5d027',
        'Split-Trend (Static)': '#ff8c24',
        'Log-Linear (Static)': '#e02b2b',
        'Baseline + Roll-β': '#7ad151',
        'Split-Trend + Roll-β': '#1b9e3e',
        'Log-Linear + Roll-β': '#6a4c93',
    }
    hatches = {v: '//' if 'Roll' in v else '' for v in variants}

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.0))
    fig.patch.set_facecolor('#e3eaf6')

    x = np.arange(len(kernel_labels))
    bar_width = 0.78 / len(variants)
    b_idx = bench_df.set_index('Model')
    bench_name = 'GJR-GARCH(1,1)'

    panels = [
        (axes[0], 'Test-RMSE', 'Test RMSE (Vol Points)', 'Next-Day RV — Test RMSE'),
        (axes[1], 'Test-R2', r'Test $R^2$', r'Next-Day RV — Test $R^2$'),
    ]

    for ax, col, ylabel, title in panels:
        ax.set_facecolor('#c7d6ee')
        ax.grid(axis='y', color='white', linestyle='-', linewidth=0.7, alpha=0.8, zorder=0)
        ax.set_axisbelow(True)

        for j, var in enumerate(variants):
            sub = pdv_df[pdv_df['Variant'] == var].set_index('Kernel')
            vals = [sub.loc[k, col] for k in kernel_labels]
            offset = (j - (len(variants) - 1) / 2.0) * bar_width
            ax.bar(
                x + offset, vals, width=bar_width * 0.94, label=var,
                color=colors[var], hatch=hatches[var],
                edgecolor='#222222' if hatches[var] else 'none',
                linewidth=0.35 if hatches[var] else 0.0, zorder=3,
            )

        ax.axhline(b_idx.loc[bench_name, col], color='#1f3b73', linestyle='--',
                   linewidth=1.8, label=bench_name, zorder=5)

        ax.set_title(title, fontsize=11.5, fontweight='bold', pad=8)
        ax.set_ylabel(ylabel, fontsize=10.5)
        ax.set_xticks(x)
        ax.set_xticklabels(kernel_labels, rotation=25, ha='right', fontsize=10)
        ax.set_xlabel('Kernel Family', fontsize=10.5)

        if col == 'Test-R2':
            ymin = min(pdv_df[col].min(), b_idx.loc[bench_name, col])
            ax.set_ylim(max(-0.1, np.floor((ymin - 0.06) * 10) / 10), min(1.0, pdv_df[col].max() + 0.10))
        else:
            ymax = max(pdv_df[col].max(), b_idx.loc[bench_name, col])
            ax.set_ylim(0.0, ymax * 1.15)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc='lower center', ncol=4, fontsize=9.2,
        frameon=True, facecolor='#d6e1f3', edgecolor='#8aa0c4',
        bbox_to_anchor=(0.5, -0.08),
    )
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.show()
    plt.close(fig)


def plot_rv_timeseries(test_dates, y_test, pred_static, pred_roll, pred_garch,
                       pdv_label, save_path=None):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.5, 6.8), sharex=True,
                                   gridspec_kw={'height_ratios': [2.2, 1.0]})

    ax1.plot(test_dates, y_test, color='#222222', alpha=0.55, linewidth=0.9, label='Realized Vol (GK-tot)')
    ax1.plot(test_dates, pred_static, color='#e67e22', linewidth=1.2,
             label=f'{pdv_label} Static (R²={r2_score(y_test, pred_static):.3f})')
    ax1.plot(test_dates, pred_roll, color='#1b9e3e', linewidth=1.2,
             label=f'{pdv_label} + Roll-β (R²={r2_score(y_test, pred_roll):.3f})')
    ax1.plot(test_dates, pred_garch, color='#1f77b4', linestyle='--', linewidth=1.1, alpha=0.85,
             label=f'GJR-GARCH(1,1) (R²={r2_score(y_test, pred_garch):.3f})')
    ax1.set_ylabel('Annualized Volatility (%)')
    ax1.set_title('Out-of-Sample Next-Day Realized Volatility Forecasts (2023–2026)')
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper right', fontsize=9.2, framealpha=0.92)

    ax2.plot(test_dates, y_test - pred_roll, color='#1b9e3e', linewidth=0.9,
             label=f'{pdv_label} + Roll-β Residual')
    ax2.axhline(0.0, color='black', linewidth=0.8)
    ax2.set_ylabel('Error (Vol Pts)')
    ax2.set_xlabel('Date')
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='upper right', fontsize=9.2)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close(fig)


def format_rv_latex_table(pdv_df, bench_df, caption, label):
    lines = [
        r'\begin{table}[htbp]',
        r'\centering',
        r'\small',
        r'\begin{tabular}{|l|l|r|r|r|r|}',
        r'\hline',
        r'Model Variant & Kernel & Train-RMSE & Test-RMSE & Train-$R^2$ & Test-$R^2$ \\ \hline',
    ]
    for var in [
        'Baseline (Static)', 'Split-Trend (Static)', 'Log-Linear (Static)',
        'Baseline + Roll-β', 'Split-Trend + Roll-β', 'Log-Linear + Roll-β',
    ]:
        for _, r in pdv_df[pdv_df['Variant'] == var].iterrows():
            v_tex = r['Variant'].replace('β', r'$\beta$')
            lines.append(
                f"{v_tex} & \\texttt{{{r['Kernel']}}} & {r['Train-RMSE']:.3f} & {r['Test-RMSE']:.3f} & "
                f"{r['Train-R2']:.3f} & {r['Test-R2']:.3f} \\\\ \\hline"
            )
    lines.append(r'\hline')
    for _, b in bench_df.iterrows():
        lines.append(
            f"{b['Model']} (Return-driven) & --- & {b['Train-RMSE']:.3f} & {b['Test-RMSE']:.3f} & "
            f"{b['Train-R2']:.3f} & {b['Test-R2']:.3f} \\\\ \\hline"
        )
    lines.extend([
        r'\end{tabular}',
        f'\\caption{{{caption}}}',
        f'\\label{{{label}}}',
        r'\end{table}',
    ])
    return '\n'.join(lines)


if __name__ == '__main__':
    pd.set_option('display.max_columns', 20)
    pd.set_option('display.width', 140)

    ohlc = download_spx_ohlc('1996-01-01', '2026-05-15')
    proxy_df = compute_daily_rv_proxies(ohlc)

    res = run_rv_experiment(
        proxy_df, max_lags=1000, train_end='2022-12-31', test_start='2023-01-01',
        lookback=126, recal_step=5, recency_decay=1.5, prior_strength=0.05,
    )

    print('\nNext-day RV (GK-tot) PDV results:')
    print(res['pdv_df'].to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    print('\nGJR-GARCH(1,1) benchmark:')
    print(res['bench_df'].to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    print('GARCH params:', {k: round(v, 5) for k, v in res['garch_params'].items()})

    plot_rv_model_comparison(res['pdv_df'], res['bench_df'], save_path='rv_1d_model_comparison.png')
    plot_rv_timeseries(
        res['test_dates'], res['y_test'],
        res['oos_predictions'][('Baseline (Static)', '2exp')],
        res['oos_predictions'][('Baseline + Roll-β', '2exp')],
        res['bench_preds']['GJR-GARCH(1,1)'],
        pdv_label='PDV-2exp',
        save_path='rv_1d_timeseries_2exp.png',
    )

    print('\n' + format_rv_latex_table(
        res['pdv_df'][res['pdv_df']['Kernel'].isin(['1exp', 'TSPL', '2exp', 'gamma'])],
        res['bench_df'],
        caption=(
            r'Out-of-sample next-day realized volatility forecasts on S\&P~500 overnight-adjusted '
            r'Garman--Klass volatility (annualized \%). Train: 2000--2022 ($N_{\mathrm{train}}=5{,}798$); '
            r'Test: 2023--2026 ($N_{\mathrm{test}}=843$, $J=1{,}000$).'
        ),
        label='tab:rv_nextday_main',
    ))
