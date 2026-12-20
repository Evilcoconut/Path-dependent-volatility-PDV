import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize
from scipy.stats import t as t_dist
from sklearn.metrics import r2_score

from log_mixmethods import KERNELS, MODEL_FAMILIES

VOL_FLOOR_TARGET = 0.1
VOL_FLOOR_QLIKE = 0.5


def _rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def _qlike_series(y_true, y_pred, floor=VOL_FLOOR_QLIKE):
    v_true = np.maximum(np.asarray(y_true, dtype=float), floor) ** 2
    v_pred = np.maximum(np.asarray(y_pred, dtype=float), floor) ** 2
    ratio = v_true / v_pred
    return ratio - np.log(ratio) - 1.0


def _qlike(y_true, y_pred, floor=VOL_FLOOR_QLIKE):
    return float(np.mean(_qlike_series(y_true, y_pred, floor=floor)))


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


def compute_proxies(ohlc):
    O, H, L, C = ohlc['Open'], ohlc['High'], ohlc['Low'], ohlc['Close']
    C_prev = C.shift(1)

    var_cc = np.log(C / C_prev) ** 2
    var_gk_intraday = np.maximum(
        0.5 * (np.log(H / L) ** 2) - (2.0 * np.log(2.0) - 1.0) * (np.log(C / O) ** 2),
        0.0,
    )
    var_gk_tot = (np.log(O / C_prev) ** 2) + var_gk_intraday

    out = pd.DataFrame(index=ohlc.index)
    out['ret_simple'] = C.pct_change()
    out['var_cc'] = var_cc
    out['rv_cc_raw'] = 100.0 * np.sqrt(252.0 * var_cc)
    out['rv_cc'] = np.maximum(out['rv_cc_raw'], VOL_FLOOR_TARGET)
    out['rv_gk_tot'] = np.maximum(100.0 * np.sqrt(252.0 * var_gk_tot), VOL_FLOOR_TARGET)
    return out


def compute_proxy_diagnostics(proxy_df, start='1999-12-16'):
    sub = proxy_df.loc[start:].dropna()
    rows = []
    for col, label in [('rv_gk_tot', 'Garman-Klass + Overnight (GK-tot)'),
                       ('rv_cc', 'Raw Close-to-Close (|r_t|)')]:
        s = sub[col]
        rows.append({
            'Proxy': label,
            'Mean': float(s.mean()),
            'Std': float(s.std()),
            'CoV': float(s.std() / s.mean()),
            'Skewness': float(s.skew()),
            'Lag-1 AC': float(s.autocorr(lag=1)),
            'Lag-5 AC': float(s.autocorr(lag=5)),
            'Days < 1.0 (%)': 100.0 * float((s < 1.0).mean()),
        })
    return pd.DataFrame(rows)


def build_cc_horizon_target(proxy_df, horizon=1):
    fwd_mean_var = (
        proxy_df['var_cc'].shift(-1).iloc[::-1]
        .rolling(horizon, min_periods=horizon).mean()
        .iloc[::-1]
    )
    return np.maximum(100.0 * np.sqrt(252.0 * fwd_mean_var), VOL_FLOOR_TARGET).rename(f'target_cc_h{horizon}')


def predict_rolling_causal_horizon(model, X_all, y_all, test_start_idx, horizon=1,
                                   lookback=126, recal_step=5, recency_decay=1.5,
                                   prior_strength=0.05, update_smearing=False):
    D_all = model._build_design(X_all)
    y_all_target = model._transform_target(y_all)

    n_test = len(y_all) - test_start_idx
    eye_k = model.tol * np.eye(model._n_design_cols)
    oos_preds = np.empty(n_test)

    for start_idx in range(0, n_test, recal_step):
        end_idx = min(start_idx + recal_step, n_test)
        hist_end = test_start_idx + start_idx - horizon + 1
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

    return oos_preds


def build_har_cc_features(proxy_df):
    rv = proxy_df['rv_cc']
    ret = proxy_df['ret_simple']
    return pd.DataFrame({
        'rv_d': rv,
        'rv_w': rv.rolling(5).mean(),
        'rv_m': rv.rolling(22).mean(),
        'r_neg_d': np.minimum(ret, 0.0),
        'r_neg_w': np.minimum(ret.rolling(5).mean(), 0.0),
        'r_neg_m': np.minimum(ret.rolling(22).mean(), 0.0),
    }, index=proxy_df.index)


def fit_predict_har(feat_all, y_all, train_end_idx, test_start_idx, horizon=1,
                    include_leverage=False, log_space=False, rolling=False,
                    lookback=126, recal_step=5, recency_decay=1.5, prior_strength=0.05):
    cols = ['rv_d', 'rv_w', 'rv_m'] + (['r_neg_d', 'r_neg_w', 'r_neg_m'] if include_leverage else [])
    Z = feat_all[cols].values.copy()

    if log_space:
        Z[:, :3] = np.log(np.maximum(Z[:, :3], VOL_FLOOR_TARGET))
        y_t = np.log(np.maximum(y_all, VOL_FLOOR_TARGET))
    else:
        y_t = y_all.astype(float)

    D = np.column_stack([np.ones(len(Z)), Z])
    D_tr, y_tr = D[:train_end_idx], y_t[:train_end_idx]
    D_te = D[test_start_idx:]

    beta_train, _, _, _ = np.linalg.lstsq(D_tr, y_tr, rcond=None)
    smear = float(np.mean(np.exp(y_tr - D_tr @ beta_train))) if log_space else 1.0

    pred_tr_raw = D_tr @ beta_train
    pred_tr = smear * np.exp(pred_tr_raw) if log_space else pred_tr_raw

    if not rolling:
        pred_te_raw = D_te @ beta_train
        pred_te = smear * np.exp(pred_te_raw) if log_space else pred_te_raw
        return pred_tr, pred_te, beta_train

    n_test = len(D_te)
    k = D.shape[1]
    eye_k = 1e-8 * np.eye(k)
    pred_te = np.empty(n_test)

    for start_idx in range(0, n_test, recal_step):
        end_idx = min(start_idx + recal_step, n_test)
        hist_end = test_start_idx + start_idx - horizon + 1
        hist_start = max(0, hist_end - lookback)

        D_rec = D[hist_start:hist_end]
        y_rec = y_t[hist_start:hist_end]
        L_curr = len(y_rec)

        ages = np.arange(L_curr - 1, -1, -1, dtype=float)
        w = np.exp(-recency_decay * ages / float(lookback))
        w /= np.mean(w)

        DtW = D_rec.T * w
        G = DtW @ D_rec
        rhs = DtW @ y_rec
        P = np.zeros((k, k))
        if prior_strength > 0.0:
            P[1:, 1:] = np.diag(prior_strength * np.maximum(np.diag(G), 1e-8)[1:])

        beta_loc = np.linalg.solve(G + P + eye_k, rhs + P @ beta_train)
        raw_blk = D_te[start_idx:end_idx] @ beta_loc
        pred_te[start_idx:end_idx] = smear * np.exp(raw_blk) if log_space else raw_blk

    return pred_tr, pred_te, beta_train


def fit_predict_gjr_garch(ret_series, train_dates, test_dates, horizon=1):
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
    persistence = alpha + 0.5 * gamma + beta

    eps_full = ret_pct.values - mu
    s2_full = _filter_var(res.x, eps_full)
    ind_full = (eps_full < 0.0).astype(float)
    v_step1 = omega + (alpha + gamma * ind_full) * (eps_full ** 2) + beta * s2_full

    if horizon == 1:
        mean_var_h = v_step1
    else:
        v_sum = v_step1.copy()
        v_curr = v_step1.copy()
        for _ in range(2, horizon + 1):
            v_curr = omega + persistence * v_curr
            v_sum += v_curr
        mean_var_h = v_sum / float(horizon)

    vol_forecast = pd.Series(np.sqrt(252.0 * np.maximum(mean_var_h, 1e-8)), index=ret_pct.index)
    return vol_forecast.loc[train_dates].values, vol_forecast.loc[test_dates].values


def run_cc_experiment(proxy_df, horizon=1, max_lags=1000, train_end='2022-12-31',
                      test_start='2023-01-01', kernels_subset=None, lookback=126,
                      recal_step=5, recency_decay=1.5, prior_strength=0.05):
    target_s = build_cc_horizon_target(proxy_df, horizon=horizon)
    ret_s = proxy_df['ret_simple']
    har_feat = build_har_cc_features(proxy_df)

    lagged = pd.concat([ret_s.shift(i) for i in range(max_lags)], axis=1)
    combined = pd.concat([lagged, har_feat, target_s.rename('target')], axis=1).dropna()

    raw_train_end_idx = int(np.sum(combined.index <= pd.Timestamp(train_end)))
    train_end_idx = raw_train_end_idx - (horizon - 1)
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
    oos_preds = {}
    for k_key, k_label in active_kernels:
        for fam_name, cls in MODEL_FAMILIES:
            model = cls(kernel_type=k_key).fit(X_train, y_train)
            pred_tr = model.predict(X_train)
            pred_te_st = model.predict(X_test)
            pred_te_rb = predict_rolling_causal_horizon(
                model, X_all, y_all, test_start_idx=test_start_idx, horizon=horizon,
                lookback=lookback, recal_step=recal_step,
                recency_decay=recency_decay, prior_strength=prior_strength,
            )

            for mode_lbl, pred_te in [(f'{fam_name} (Static)', pred_te_st), (f'{fam_name} + Roll-β', pred_te_rb)]:
                oos_preds[(mode_lbl, k_label)] = pred_te
                records.append({
                    'Kernel': k_label,
                    'Family': fam_name,
                    'Variant': mode_lbl,
                    'Train-RMSE': _rmse(y_train, pred_tr),
                    'Test-RMSE': _rmse(y_test, pred_te),
                    'Train-R2': float(r2_score(y_train, pred_tr)),
                    'Test-R2': float(r2_score(y_test, pred_te)),
                    'Train-QLIKE': _qlike(y_train, pred_tr),
                    'Test-QLIKE': _qlike(y_test, pred_te),
                })

    pdv_df = pd.DataFrame(records)

    bench_records = []
    bench_preds = {}
    har_specs = [
        ('HAR-RV (CC, Static)', dict(include_leverage=False, log_space=False, rolling=False)),
        ('Log-HAR-RV (CC, Static)', dict(include_leverage=False, log_space=True, rolling=False)),
        ('LHAR-RV (CC, Static)', dict(include_leverage=True, log_space=False, rolling=False)),
        ('HAR-RV (CC) + Roll-β', dict(include_leverage=False, log_space=False, rolling=True)),
    ]
    for b_name, kwargs in har_specs:
        tr_p, te_p, _ = fit_predict_har(
            combined, y_all, train_end_idx, test_start_idx, horizon=horizon,
            lookback=lookback, recal_step=recal_step,
            recency_decay=recency_decay, prior_strength=prior_strength, **kwargs,
        )
        bench_preds[b_name] = te_p
        bench_records.append({
            'Model': b_name,
            'Train-RMSE': _rmse(y_train, tr_p),
            'Test-RMSE': _rmse(y_test, te_p),
            'Train-R2': float(r2_score(y_train, tr_p)),
            'Test-R2': float(r2_score(y_test, te_p)),
            'Train-QLIKE': _qlike(y_train, tr_p),
            'Test-QLIKE': _qlike(y_test, te_p),
        })

    garch_tr, garch_te = fit_predict_gjr_garch(proxy_df['ret_simple'], train_dates, test_dates, horizon=horizon)
    bench_preds['GJR-GARCH(1,1)'] = garch_te
    bench_records.append({
        'Model': 'GJR-GARCH(1,1)',
        'Train-RMSE': _rmse(y_train, garch_tr),
        'Test-RMSE': _rmse(y_test, garch_te),
        'Train-R2': float(r2_score(y_train, garch_tr)),
        'Test-R2': float(r2_score(y_test, garch_te)),
        'Train-QLIKE': _qlike(y_train, garch_tr),
        'Test-QLIKE': _qlike(y_test, garch_te),
    })

    if horizon == 1:
        scale_abs = np.sqrt(2.0 / np.pi)
        bench_preds['GJR-GARCH(1,1) [abs-scaled]'] = scale_abs * garch_te
        bench_records.append({
            'Model': 'GJR-GARCH(1,1) [abs-scaled]',
            'Train-RMSE': _rmse(y_train, scale_abs * garch_tr),
            'Test-RMSE': _rmse(y_test, scale_abs * garch_te),
            'Train-R2': float(r2_score(y_train, scale_abs * garch_tr)),
            'Test-R2': float(r2_score(y_test, scale_abs * garch_te)),
            'Train-QLIKE': _qlike(y_train, scale_abs * garch_tr),
            'Test-QLIKE': _qlike(y_test, scale_abs * garch_te),
        })

    bench_df = pd.DataFrame(bench_records)

    best_st = pdv_df[pdv_df['Variant'].str.contains('Static')].sort_values('Test-RMSE').iloc[0]
    best_rb = pdv_df[pdv_df['Variant'].str.contains('Roll-β')].sort_values('Test-RMSE').iloc[0]
    best_ql = pdv_df.sort_values('Test-QLIKE').iloc[0]

    candidates = {
        f"{row['Variant']} [{row['Kernel']}]": oos_preds[(row['Variant'], row['Kernel'])]
        for row in (best_st, best_rb, best_ql)
    }

    dm_benchmarks = ['GJR-GARCH(1,1)', 'HAR-RV (CC, Static)', 'LHAR-RV (CC, Static)']
    if horizon == 1:
        dm_benchmarks.insert(1, 'GJR-GARCH(1,1) [abs-scaled]')

    dm_rows = []
    for m_name, m_pred in candidates.items():
        se_m = (y_test - m_pred) ** 2
        ql_m = _qlike_series(y_test, m_pred)
        for b_name in dm_benchmarks:
            b_pred = bench_preds[b_name]
            dm_se, p_se = diebold_mariano_test(se_m, (y_test - b_pred) ** 2, horizon=horizon)
            dm_ql, p_ql = diebold_mariano_test(ql_m, _qlike_series(y_test, b_pred), horizon=horizon)
            dm_rows.append({
                'PDV Model': m_name, 'Benchmark': b_name,
                'DM (MSE)': dm_se, 'p (MSE)': p_se,
                'DM (QLIKE)': dm_ql, 'p (QLIKE)': p_ql,
            })

    return {
        'pdv_df': pdv_df,
        'bench_df': bench_df,
        'dm_df': pd.DataFrame(dm_rows),
        'oos_preds': oos_preds,
        'bench_preds': bench_preds,
        'y_test': y_test,
        'test_dates': test_dates,
    }


def plot_proxy_noise_comparison(proxy_df, save_path='app_proxy_gk_vs_cc.png'):
    sub = proxy_df.loc['2023-01-01':].dropna()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.0, 5.8), sharex=True, sharey=True)

    ax1.plot(sub.index, sub['rv_gk_tot'], color='#1f77b4', linewidth=0.9)
    ax1.set_title('Overnight-Adjusted Garman–Klass Daily Volatility Proxy (GK-tot, 2023–2026)')
    ax1.set_ylabel('Annualized Vol (%)')
    ax1.grid(True, alpha=0.3)

    ax2.plot(sub.index, sub['rv_cc'], color='#d62728', linewidth=0.85, alpha=0.85)
    ax2.set_title(r'Raw Close-to-Close Daily Volatility Proxy ($100\sqrt{252}\,|\ln(C_t/C_{t-1})|$, 2023–2026)')
    ax2.set_ylabel('Annualized Vol (%)')
    ax2.set_xlabel('Date')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_cc_bar_comparison(pdv_df, bench_df, save_path='app_rv_1d_cc_comparison.png'):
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

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    fig.patch.set_facecolor('#e3eaf6')

    x = np.arange(len(kernel_labels))
    bar_width = 0.78 / len(variants)
    b_idx = bench_df.set_index('Model')

    bench_lines = [
        ('GJR-GARCH(1,1) [abs-scaled]', '#1f3b73', ':'),
        ('HAR-RV (CC, Static)', '#111111', '--'),
        ('LHAR-RV (CC, Static)', '#8b0000', '-.'),
    ]
    panels = [
        (axes[0], 'Test-RMSE', 'Test RMSE (Vol Points)', '1d Close-to-Close RV — Test RMSE'),
        (axes[1], 'Test-R2', r'Test $R^2$', r'1d Close-to-Close RV — Test $R^2$'),
        (axes[2], 'Test-QLIKE', 'Test QLIKE (lower=better)', '1d Close-to-Close RV — Test QLIKE'),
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

        for b_name, b_col, b_ls in bench_lines:
            if b_name in b_idx.index:
                ax.axhline(b_idx.loc[b_name, col], color=b_col, linestyle=b_ls,
                           linewidth=1.6, label=b_name, zorder=5)

        ax.set_title(title, fontsize=11.5, fontweight='bold', pad=8)
        ax.set_ylabel(ylabel, fontsize=10.5)
        ax.set_xticks(x)
        ax.set_xticklabels(kernel_labels, rotation=25, ha='right', fontsize=10)
        ax.set_xlabel('Kernel Family', fontsize=10.5)

        if col == 'Test-R2':
            ymin = min(pdv_df[col].min(), b_idx.loc[[b[0] for b in bench_lines], col].min())
            ymax = max(pdv_df[col].max(), b_idx.loc[[b[0] for b in bench_lines], col].max())
            ax.set_ylim(max(-0.2, np.floor((ymin - 0.05) * 20) / 20), min(1.0, ymax + 0.08))
        else:
            ymax = max(pdv_df[col].max(), b_idx.loc[[b[0] for b in bench_lines], col].max())
            ax.set_ylim(0.0, ymax * 1.15)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc='lower center', ncol=5, fontsize=8.8,
        frameon=True, facecolor='#d6e1f3', edgecolor='#8aa0c4',
        bbox_to_anchor=(0.5, -0.06),
    )
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)


def format_cc_latex_table(pdv_df, bench_df, caption, label):
    lines = [
        r'\begin{table}[htbp]',
        r'\centering',
        r'\scriptsize',
        r'\begin{tabular}{|l|l|r|r|r|r|r|r|}',
        r'\hline',
        r'Model Variant & Kernel & Train-RMSE & Test-RMSE & Train-$R^2$ & Test-$R^2$ & Train-QLIKE & Test-QLIKE \\ \hline',
    ]
    for _, r in pdv_df.iterrows():
        v_tex = r['Variant'].replace('β', r'$\beta$')
        lines.append(
            f"{v_tex} & \\texttt{{{r['Kernel']}}} & {r['Train-RMSE']:.3f} & {r['Test-RMSE']:.3f} & "
            f"{r['Train-R2']:.3f} & {r['Test-R2']:.3f} & {r['Train-QLIKE']:.3f} & {r['Test-QLIKE']:.3f} \\\\ \\hline"
        )
    lines.append(r'\hline')
    for _, b in bench_df.iterrows():
        m_tex = b['Model'].replace('β', r'$\beta$')
        lines.append(
            f"{m_tex} & --- & {b['Train-RMSE']:.3f} & {b['Test-RMSE']:.3f} & "
            f"{b['Train-R2']:.3f} & {b['Test-R2']:.3f} & {b['Train-QLIKE']:.3f} & {b['Test-QLIKE']:.3f} \\\\ \\hline"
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
    pd.set_option('display.width', 155)

    ohlc = download_spx_ohlc('1996-01-01', '2026-05-15')
    proxy_df = compute_proxies(ohlc)

    diag_df = compute_proxy_diagnostics(proxy_df, start='1999-12-16')
    print('\nDaily volatility proxy diagnostics:')
    print(diag_df.to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    plot_proxy_noise_comparison(proxy_df, save_path='app_proxy_gk_vs_cc.png')

    res_1d = run_cc_experiment(
        proxy_df, horizon=1, max_lags=1000,
        lookback=126, recal_step=5, recency_decay=1.5, prior_strength=0.05,
    )
    print('\nClose-to-close next-day RV (h=1) PDV models:')
    print(res_1d['pdv_df'].to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    print('\nClose-only benchmarks:')
    print(res_1d['bench_df'].to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    print('\nDiebold-Mariano tests (h=1):')
    print(res_1d['dm_df'].to_string(index=False, float_format=lambda v: f'{v:.4f}'))

    plot_cc_bar_comparison(res_1d['pdv_df'], res_1d['bench_df'], save_path='app_rv_1d_cc_comparison.png')

    print('\n' + format_cc_latex_table(
        res_1d['pdv_df'],
        res_1d['bench_df'],
        caption=(
            r'Out-of-sample next-day ($h=1$) realized volatility forecasts using raw close-to-close '
            r'absolute returns $100\sqrt{252}\,|\ln(C_{t+1}/C_t)|$ (2023--2026, $N_{\mathrm{test}}=843$).'
        ),
        label='tab:app_rv_cc_full',
    ))

    for h in (5, 22):
        res_h = run_cc_experiment(
            proxy_df, horizon=h, max_lags=1000, kernels_subset=['TSPL', '2exp', 'gamma'],
            lookback=126, recal_step=5, recency_decay=1.5, prior_strength=0.05,
        )
        print(f'\nClose-to-close horizon h={h} PDV models:')
        print(res_h['pdv_df'].to_string(index=False, float_format=lambda v: f'{v:.3f}'))
        print(f'\nClose-to-close horizon h={h} benchmarks:')
        print(res_h['bench_df'].to_string(index=False, float_format=lambda v: f'{v:.3f}'))
