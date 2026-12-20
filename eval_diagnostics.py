import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import t as t_dist
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from log_mixmethods import (
    KERNELS,
    BaselinePDVEstimator,
    SplitTrendPDVEstimator,
)


def _rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def diebold_mariano_test(loss_model, loss_bench, horizon=1):
    d = np.asarray(loss_model, dtype=float) - np.asarray(loss_bench, dtype=float)
    T = len(d)
    d_mean = float(np.mean(d))
    d_c = d - d_mean

    max_lag = max(horizon - 1, int(np.floor(4.0 * (T / 100.0) ** (2.0 / 9.0))))
    var_hac = float(np.dot(d_c, d_c) / T)
    for lag in range(1, max_lag + 1):
        w = 1.0 - lag / (max_lag + 1.0)
        var_hac += 2.0 * w * float(np.dot(d_c[lag:], d_c[:-lag]) / T)

    if var_hac <= 1e-16:
        return 0.0, 1.0

    dm_raw = d_mean / np.sqrt(var_hac / T)
    hln = np.sqrt((T + 1.0 - 2.0 * horizon + horizon * (horizon - 1.0) / T) / T)
    dm_stat = float(dm_raw * hln)
    p_val = float(2.0 * t_dist.sf(np.abs(dm_stat), df=T - 1))
    return dm_stat, p_val


def _download_close(ticker, start, end):
    close = yf.download(ticker, start=start, end=end, progress=False)['Close']
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    return close.squeeze()


def predict_intercept_only_rolling(model, X_test, y_test, lookback=126, recal_step=5, recency_decay=1.5):
    D_test = model._build_design(X_test)
    y_arr = np.asarray(y_test, dtype=float)
    D_full = np.vstack([model.D_train_, D_test])
    y_full = np.concatenate([model.y_target_train_, y_arr])
    init_len = len(model.y_target_train_)

    n_test = len(y_arr)
    preds = np.empty(n_test)
    slope_beta = model.beta_[1:]

    for start_idx in range(0, n_test, recal_step):
        end_idx = min(start_idx + recal_step, n_test)
        hist_end = init_len + start_idx
        hist_start = max(0, hist_end - lookback)

        D_rec = D_full[hist_start:hist_end]
        y_rec = y_full[hist_start:hist_end]
        L_curr = len(y_rec)

        if recency_decay > 0.0:
            ages = np.arange(L_curr - 1, -1, -1, dtype=float)
            w = np.exp(-recency_decay * ages / float(lookback))
            w /= np.mean(w)
        else:
            w = np.ones(L_curr, dtype=float)

        resid = y_rec - (D_rec[:, 1:] @ slope_beta)
        b0_local = float(np.sum(w * resid) / np.sum(w))
        preds[start_idx:end_idx] = b0_local + (D_test[start_idx:end_idx, 1:] @ slope_beta)

    return preds


def build_lagged_vix_benchmarks(vix_full, train_dates, test_dates, recal_step=5):
    v = vix_full.dropna().copy()
    v_w = v.rolling(5).mean()
    v_m = v.rolling(22).mean()
    preds = {}

    preds['Daily RW (VIX_{t-1})'] = v.shift(1).loc[test_dates].values

    df_ar1 = pd.DataFrame({'y': v, 'lag1': v.shift(1)}).dropna()
    X_ar1_tr = np.column_stack([np.ones(len(df_ar1.loc[train_dates])), df_ar1.loc[train_dates, 'lag1'].values])
    c_ar1, phi_ar1 = np.linalg.lstsq(X_ar1_tr, df_ar1.loc[train_dates, 'y'].values, rcond=None)[0]
    preds['Daily AR(1)-VIX'] = c_ar1 + phi_ar1 * df_ar1.loc[test_dates, 'lag1'].values

    df_har1 = pd.DataFrame({'y': v, 'd': v.shift(1), 'w': v_w.shift(1), 'm': v_m.shift(1)}).dropna()
    X_har_tr = np.column_stack([np.ones(len(df_har1.loc[train_dates])), df_har1.loc[train_dates, ['d', 'w', 'm']].values])
    b_har1 = np.linalg.lstsq(X_har_tr, df_har1.loc[train_dates, 'y'].values, rcond=None)[0]
    X_har_te = np.column_stack([np.ones(len(df_har1.loc[test_dates])), df_har1.loc[test_dates, ['d', 'w', 'm']].values])
    preds['Daily HAR-VIX'] = X_har_te @ b_har1

    har_h_betas = {}
    for h in range(1, recal_step + 1):
        df_h = pd.DataFrame({'y': v, 'd': v.shift(h), 'w': v_w.shift(h), 'm': v_m.shift(h)}).dropna()
        X_tr_h = np.column_stack([np.ones(len(df_h.loc[train_dates])), df_h.loc[train_dates, ['d', 'w', 'm']].values])
        har_h_betas[h] = np.linalg.lstsq(X_tr_h, df_h.loc[train_dates, 'y'].values, rcond=None)[0]

    n_test = len(test_dates)
    wk_rw = np.empty(n_test)
    wk_ar1 = np.empty(n_test)
    wk_har = np.empty(n_test)

    idx_lookup = pd.Series(np.arange(len(v)), index=v.index)
    v_vals, vw_vals, vm_vals = v.values, v_w.values, v_m.values

    for start_idx in range(0, n_test, recal_step):
        end_idx = min(start_idx + recal_step, n_test)
        pos = int(idx_lookup.loc[test_dates[start_idx]]) - 1
        v_anchor = v_vals[pos]
        feat_anchor = np.array([1.0, v_vals[pos], vw_vals[pos], vm_vals[pos]])

        for offset in range(end_idx - start_idx):
            h = offset + 1
            wk_rw[start_idx + offset] = v_anchor
            wk_ar1[start_idx + offset] = (phi_ar1 ** h) * v_anchor + c_ar1 * (1.0 - phi_ar1 ** h) / (1.0 - phi_ar1)
            wk_har[start_idx + offset] = float(feat_anchor @ har_h_betas[h])

    preds['Weekly RW (VIX_{t_m-1})'] = wk_rw
    preds['Weekly AR(1)-VIX'] = wk_ar1
    preds['Weekly HAR-VIX'] = wk_har
    return preds


def effective_memory_stats(K, dt=1 / 252):
    days = np.arange(1, len(K) + 1, dtype=float)
    weights = K * dt
    weights /= np.sum(weights)
    cdf = np.cumsum(weights)
    return (
        float(np.interp(0.50, cdf, days)),
        float(np.interp(0.90, cdf, days)),
        float(np.sum(days * weights)),
    )


def format_eta_string(kernel_type, eta_sub):
    if kernel_type == '1exp':
        lam = eta_sub[0]
        hl = np.log(2) / lam * 252 if lam > 1e-8 else np.inf
        return f'lam={lam:.2f} (t1/2={hl:.1f}d)'
    if kernel_type == '2exp':
        l0, l1, th = eta_sub
        if l1 > l0:
            l0, l1, th = l1, l0, 1.0 - th
        hl0 = np.log(2) / l0 * 252 if l0 > 1e-8 else np.inf
        hl1 = np.log(2) / l1 * 252 if l1 > 1e-8 else np.inf
        return f'l0={l0:.1f} ({hl0:.1f}d), l1={l1:.2f} ({hl1:.0f}d), th={th:.2f}'
    if kernel_type == '3exp':
        l0, l1, l2, t0, t1 = eta_sub
        comps = sorted([(l0, 1 - t0), (l1, t0 * (1 - t1)), (l2, t0 * t1)], key=lambda x: -x[0])
        return ', '.join(f'l={c[0]:.1f}(w={c[1]:.2f})' for c in comps)
    if kernel_type == 'powerlaw':
        return f'alpha={eta_sub[0]:.3f}'
    if kernel_type == 'ts_powerlaw':
        return f'alpha={eta_sub[0]:.3f}, delta={eta_sub[1]:.4f} ({eta_sub[1] * 252:.1f}d)'
    if kernel_type == 'gamma':
        lam = eta_sub[1]
        cut = 252.0 / lam if lam > 1e-8 else np.inf
        return f'alpha={eta_sub[0]:.3f}, lam={lam:.2f} (1/l={cut:.0f}d)'
    return str(np.round(eta_sub, 3))


def plot_kernel_pipeline(model, X_train, y_train, save_path='fig_sec33_kernel_pipeline_tspl.png'):
    max_lags = X_train.shape[1]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(np.hstack([X_train, X_train ** 2]))
    ridge = RidgeCV(alphas=model.ridge_alphas, fit_intercept=True).fit(X_scaled, y_train)
    rmse_ridge = _rmse(y_train, ridge.predict(X_scaled))

    safe_scale = np.where(scaler.scale_ == 0, 1.0, scaler.scale_)
    raw_coef = ridge.coef_ / safe_scale
    raw_w1 = -raw_coef[:max_lags]
    raw_w2 = raw_coef[max_lags:]

    def std_1y(s):
        return (s / np.mean(np.abs(s[:252])))[:252]

    def eval_eta_rmse(eta):
        D = np.empty((X_train.shape[0], 3))
        D[:, 0] = 1.0
        model._update_design_matrix(eta, X_train, X_train ** 2, D)
        beta = model._solve_linear(D, y_train)
        return _rmse(y_train, D @ beta)

    tau = model.timestamps_[:252]
    p = model.n_params_per_kernel

    K1_init = model.kernel_func(model.timestamps_, *model.eta_initial_[:p])
    K2_init = model.kernel_func(model.timestamps_, *model.eta_initial_[p:])
    rmse_init = eval_eta_rmse(model.eta_initial_)

    K1_fin = model.kernel_func(model.timestamps_, *model.eta_[:p])
    K2_fin = model.kernel_func(model.timestamps_, *model.eta_[p:])
    rmse_fin = _rmse(y_train, model.predict(X_train))

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8), sharey=True)
    panels = [
        (axes[0], std_1y(raw_w1), std_1y(raw_w2), r'$-\hat{\alpha}_{1,j}$ (Trend)', r'$\hat{\alpha}_{2,j}$ (Variance)',
         f'1. Taylor–Ridge Proxy\nTrain RMSE: {rmse_ridge:.2f} pts'),
        (axes[1], std_1y(K1_init), std_1y(K2_init), r'$K_1^{(0)}(\tau)$ (Trend)', r'$K_2^{(0)}(\tau)$ (Variance)',
         f'2. Initial Curve Fit ({model.kernel_type})\nTrain RMSE: {rmse_init:.2f} pts'),
        (axes[2], std_1y(K1_fin), std_1y(K2_fin), r'$\hat{K}_1(\tau)$ (Trend)', r'$\hat{K}_2(\tau)$ (Variance)',
         f'3. Final TRF-VarPro ({model.kernel_type})\nTrain RMSE: {rmse_fin:.2f} pts'),
    ]

    for ax, y1, y2, l1, l2, title in panels:
        ax.plot(tau, y1, label=l1, color='#1f77b4', linewidth=1.4)
        ax.plot(tau, y2, label=l2, color='#ff7f0e', linewidth=1.4)
        ax.set_title(title, fontsize=11.5, fontweight='bold')
        ax.set_xlabel(r'Lag $\tau$ (trading years)', fontsize=10.5)
        ax.set_xlim(-0.03, 1.03)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right', fontsize=9.5, framealpha=0.92)

    axes[0].set_ylabel('Standardized Kernel Weight (1Y mean = 1)', fontsize=10.5)
    ymax = min(22.0, max(np.max(std_1y(K1_fin)), np.max(std_1y(K2_fin))) * 1.15)
    axes[0].set_ylim(-1.5, ymax)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_multikernel_shapes(fitted_baseline, save_path='fig_sec4_multikernel_shapes.png'):
    order = ['TSPL', '2exp', '3exp', 'gamma', 'PL', '1exp']
    fig, axes = plt.subplots(3, 2, figsize=(11.0, 11.5))

    for idx, k_lbl in enumerate(order):
        ax = axes.flat[idx]
        m = fitted_baseline[k_lbl]
        p = m.n_params_per_kernel

        tau = m.timestamps_[:252]
        K1 = m.kernel_func(m.timestamps_, *m.eta_[:p])[:252]
        K2 = m.kernel_func(m.timestamps_, *m.eta_[p:])[:252]

        ax.plot(tau, K1, label=r'$K_1$', color='#d64550', linewidth=1.3)
        ax.plot(tau, K2, label=r'$K_2$', color='#2b83ba', linewidth=1.3)
        ax.set_title(k_lbl, fontsize=13.5)
        ax.set_xlim(-0.04, 1.04)
        ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.grid(True, alpha=0.3, linewidth=0.7)
        ax.legend(loc='upper right', fontsize=10, framealpha=0.85)
        if idx >= 4:
            ax.set_xlabel(r'$\tau$ (in years)', fontsize=11.5)

    plt.tight_layout(h_pad=1.2, w_pad=1.2)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_rolling_beta_trajectories(dates_blocks, betas_roll, beta_static, title, save_path):
    fig, axes = plt.subplots(3, 1, figsize=(12.0, 7.6), sharex=True)
    specs = [
        (r'Intercept $\hat{\beta}_{0,t}$ (VIX floor)', '#1b9e3e'),
        (r'Trend Slope $\hat{\beta}_{1,t}$ (Leverage)', '#1f77b4'),
        (r'Volatility Slope $\hat{\beta}_{2,t}$ (Clustering)', '#d95f02'),
    ]
    for i, (ylabel, color) in enumerate(specs):
        axes[i].plot(dates_blocks, betas_roll[:, i], color=color, linewidth=1.35, label=r'Weekly Rolling-$\beta$')
        axes[i].axhline(beta_static[i], color='#222222', linestyle='--', linewidth=1.2,
                        label=f'Static Prior ({beta_static[i]:.2f})')
        axes[i].set_ylabel(ylabel, fontsize=10.5)
        axes[i].grid(True, alpha=0.3)
        axes[i].legend(loc='upper right', fontsize=9.2, framealpha=0.92)

    axes[0].set_title(title, fontsize=12.5, fontweight='bold')
    axes[-1].set_xlabel('Recalibration Date', fontsize=10.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    pd.set_option('display.max_columns', 20)
    pd.set_option('display.width', 160)

    spx = _download_close('^GSPC', '1996-01-01', '2026-05-15')
    vix = _download_close('^VIX', '1996-01-01', '2026-05-15')

    ret = spx.pct_change()
    lagged = pd.concat([ret.shift(i) for i in range(1000)], axis=1)
    data = pd.concat([lagged, vix.rename('target')], axis=1).dropna()

    train_data = data.loc[:'2022-12-31']
    test_data = data.loc['2023-01-01':]
    X_train, y_train = train_data.iloc[:, :-1].values, train_data['target'].values
    X_test, y_test = test_data.iloc[:, :-1].values, test_data['target'].values

    fitted_base = {}
    param_rows = []
    for k_key, k_lbl in KERNELS:
        m = BaselinePDVEstimator(kernel_type=k_key).fit(X_train, y_train)
        fitted_base[k_lbl] = m

        p = m.n_params_per_kernel
        K1 = m.kernel_func(m.timestamps_, *m.eta_[:p])
        K2 = m.kernel_func(m.timestamps_, *m.eta_[p:])
        t50_1, t90_1, _ = effective_memory_stats(K1, m.dt)
        t50_2, t90_2, _ = effective_memory_stats(K2, m.dt)

        param_rows.append({
            'Kernel': k_lbl,
            'beta_0': m.beta_[0],
            'beta_1': m.beta_[1],
            'beta_2': m.beta_[2],
            'K1 params': format_eta_string(k_key, m.eta_[:p]),
            'K1 t50/t90 (d)': f'{t50_1:.1f} / {t90_1:.0f}',
            'K2 params': format_eta_string(k_key, m.eta_[p:]),
            'K2 t50/t90 (d)': f'{t50_2:.1f} / {t90_2:.0f}',
        })

    print('\nFitted baseline parameters (2000-2022):')
    print(pd.DataFrame(param_rows).to_string(index=False, float_format=lambda v: f'{v:.3f}'))

    fitted_split = {}
    split_rows = []
    for k_key, k_lbl in [('ts_powerlaw', 'TSPL'), ('2exp', '2exp'), ('gamma', 'gamma')]:
        ms = SplitTrendPDVEstimator(kernel_type=k_key).fit(X_train, y_train)
        fitted_split[k_lbl] = ms
        split_rows.append({
            'Kernel': k_lbl,
            'beta_0': ms.beta_[0],
            'beta_1^-': ms.beta_[1],
            'beta_1^+': ms.beta_[2],
            'beta_2': ms.beta_[3],
        })
    print('\nFitted Split-Trend weights (2000-2022):')
    print(pd.DataFrame(split_rows).to_string(index=False, float_format=lambda v: f'{v:.3f}'))

    plot_kernel_pipeline(fitted_base['TSPL'], X_train, y_train)
    plot_multikernel_shapes(fitted_base)

    vix_benchmarks = build_lagged_vix_benchmarks(vix, train_data.index, test_data.index, recal_step=5)
    pdv_preds = {
        'Baseline (Static) [TSPL]': fitted_base['TSPL'].predict(X_test),
        'Baseline + Roll-beta_0 Only [TSPL]': predict_intercept_only_rolling(fitted_base['TSPL'], X_test, y_test),
        'Baseline + Roll-beta [TSPL]': fitted_base['TSPL'].predict_rolling(X_test, y_test),
        'Split-Trend + Roll-beta [TSPL]': fitted_split['TSPL'].predict_rolling(X_test, y_test),
        'Baseline + Roll-beta_0 Only [2exp]': predict_intercept_only_rolling(fitted_base['2exp'], X_test, y_test),
        'Baseline + Roll-beta [2exp]': fitted_base['2exp'].predict_rolling(X_test, y_test),
        'Split-Trend + Roll-beta [2exp]': fitted_split['2exp'].predict_rolling(X_test, y_test),
    }

    bench_rows = [
        {'Model': name, 'Test-RMSE': _rmse(y_test, p), 'Test-R2': float(r2_score(y_test, p)),
         'MAE': float(np.mean(np.abs(y_test - p)))}
        for name, p in {**pdv_preds, **vix_benchmarks}.items()
    ]
    print('\nPDV vs lagged-VIX benchmarks (2023-2026):')
    print(pd.DataFrame(bench_rows).to_string(index=False, float_format=lambda v: f'{v:.3f}'))

    dm_rows = []
    for pdv_name in ['Split-Trend + Roll-beta [TSPL]', 'Baseline + Roll-beta [2exp]']:
        se_m = (y_test - pdv_preds[pdv_name]) ** 2
        targets = [
            ('Baseline (Static) [TSPL]', pdv_preds['Baseline (Static) [TSPL]']),
            ('Baseline + Roll-beta_0 Only [TSPL]', pdv_preds['Baseline + Roll-beta_0 Only [TSPL]']),
            *vix_benchmarks.items(),
        ]
        for b_name, b_pred in targets:
            dm_stat, p_val = diebold_mariano_test(se_m, (y_test - b_pred) ** 2, horizon=5)
            dm_rows.append({'PDV Model': pdv_name, 'Benchmark': b_name, 'DM': dm_stat, 'p-val': p_val})
    print('\nDiebold-Mariano tests (2023-2026):')
    print(pd.DataFrame(dm_rows).to_string(index=False, float_format=lambda v: f'{v:.4f}'))

    val_tr = data.loc[:'2014-12-31']
    val_te = data.loc['2015-01-01':'2022-12-31']
    X_vtr, y_vtr = val_tr.iloc[:, :-1].values, val_tr['target'].values
    X_vte, y_vte = val_te.iloc[:, :-1].values, val_te['target'].values

    m_val_tspl = BaselinePDVEstimator(kernel_type='ts_powerlaw').fit(X_vtr, y_vtr)
    m_val_2exp = BaselinePDVEstimator(kernel_type='2exp').fit(X_vtr, y_vtr)

    grid = [
        ('Default (L=126, step=5, k=1.5, rho=0.05)', 126, 5, 1.5, 0.05),
        ('Lookback L=63 (3m)', 63, 5, 1.5, 0.05),
        ('Lookback L=252 (1y)', 252, 5, 1.5, 0.05),
        ('Lookback L=504 (2y)', 504, 5, 1.5, 0.05),
        ('Prior rho=0.00 (unregularized)', 126, 5, 1.5, 0.00),
        ('Prior rho=0.01 (weak)', 126, 5, 1.5, 0.01),
        ('Prior rho=0.15 (strong)', 126, 5, 1.5, 0.15),
        ('Prior rho=0.50 (very strong)', 126, 5, 1.5, 0.50),
        ('Prior rho=inf (beta_0 only)', 126, 5, 1.5, None),
        ('Recency kappa=0.0 (uniform)', 126, 5, 0.0, 0.05),
        ('Recency kappa=3.0 (fast decay)', 126, 5, 3.0, 0.05),
        ('Step Delta=1 (daily)', 126, 1, 1.5, 0.05),
        ('Step Delta=21 (monthly)', 126, 21, 1.5, 0.05),
    ]

    sens_rows = []
    for label, L, step, kappa, rho in grid:
        row = {'Configuration': label}
        for tag, m_val, m_tst in [('TSPL', m_val_tspl, fitted_base['TSPL']), ('2exp', m_val_2exp, fitted_base['2exp'])]:
            if rho is None:
                p_val = predict_intercept_only_rolling(m_val, X_vte, y_vte, lookback=L, recal_step=step, recency_decay=kappa)
                p_tst = predict_intercept_only_rolling(m_tst, X_test, y_test, lookback=L, recal_step=step, recency_decay=kappa)
            else:
                p_val = m_val.predict_rolling(X_vte, y_vte, lookback=L, recal_step=step, recency_decay=kappa, prior_strength=rho)
                p_tst = m_tst.predict_rolling(X_test, y_test, lookback=L, recal_step=step, recency_decay=kappa, prior_strength=rho)
            row[f'{tag} Val RMSE'] = _rmse(y_vte, p_val)
            row[f'{tag} Val R2'] = float(r2_score(y_vte, p_val))
            row[f'{tag} Test RMSE'] = _rmse(y_test, p_tst)
            row[f'{tag} Test R2'] = float(r2_score(y_test, p_tst))
        sens_rows.append(row)

    sens_rows.append({
        'Configuration': 'Static Baseline (no rolling)',
        'TSPL Val RMSE': _rmse(y_vte, m_val_tspl.predict(X_vte)),
        'TSPL Val R2': float(r2_score(y_vte, m_val_tspl.predict(X_vte))),
        'TSPL Test RMSE': _rmse(y_test, fitted_base['TSPL'].predict(X_test)),
        'TSPL Test R2': float(r2_score(y_test, fitted_base['TSPL'].predict(X_test))),
        '2exp Val RMSE': _rmse(y_vte, m_val_2exp.predict(X_vte)),
        '2exp Val R2': float(r2_score(y_vte, m_val_2exp.predict(X_vte))),
        '2exp Test RMSE': _rmse(y_test, fitted_base['2exp'].predict(X_test)),
        '2exp Test R2': float(r2_score(y_test, fitted_base['2exp'].predict(X_test))),
    })
    print('\nRolling-beta hyperparameter sensitivity:')
    print(pd.DataFrame(sens_rows).to_string(index=False, float_format=lambda v: f'{v:.3f}'))

    fitted_base['2exp'].predict_rolling(X_test, y_test, lookback=126, recal_step=5, recency_decay=1.5, prior_strength=0.05)
    plot_rolling_beta_trajectories(
        test_data.index[::5],
        fitted_base['2exp'].rolling_betas_,
        fitted_base['2exp'].beta_,
        title=r'Weekly Rolling-$\beta$ Parameter Trajectories (2023–2026 Test, 2exp Frozen Kernel)',
        save_path='fig_sec62_rolling_betas_2023_2026.png',
    )

    long_te = data.loc['2015-01-01':]
    m_val_2exp.predict_rolling(
        long_te.iloc[:, :-1].values, long_te['target'].values,
        lookback=126, recal_step=5, recency_decay=1.5, prior_strength=0.05,
    )
    plot_rolling_beta_trajectories(
        long_te.index[::5],
        m_val_2exp.rolling_betas_,
        m_val_2exp.beta_,
        title=r'Multi-Regime Rolling-$\beta$ Trajectories (2015–2026, Frozen 2000–2014 2exp Kernel)',
        save_path='fig_sec62_rolling_betas_2015_2026.png',
    )
