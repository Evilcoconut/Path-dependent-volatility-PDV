import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import brentq
from scipy.stats import norm

from log_mixmethods import BaselinePDVEstimator


def download_spx_and_vix(start='1996-01-01', end='2026-05-15'):
    df_spx = yf.download('^GSPC', start=start, end=end, progress=False)
    if isinstance(df_spx.columns, pd.MultiIndex):
        df_spx.columns = df_spx.columns.get_level_values(0)
    ohlc = df_spx[['Open', 'High', 'Low', 'Close']].copy().dropna()
    bad = (ohlc['Open'] <= 0) | (ohlc['High'] <= 0) | (ohlc['Low'] <= 0) | (ohlc['High'] < ohlc['Low'])
    if bad.any():
        for col in ('Open', 'High', 'Low'):
            ohlc.loc[bad, col] = ohlc.loc[bad, 'Close']

    vix = yf.download('^VIX', start=start, end=end, progress=False)['Close']
    if isinstance(vix, pd.DataFrame):
        vix = vix.iloc[:, 0]
    return ohlc, vix.squeeze()


def extract_continuous_2exp_params(model):
    dt = model.dt
    t = model.timestamps_

    l10, l11, th1 = model.eta_[:3]
    if l11 > l10:
        l10, l11, th1 = l11, l10, 1.0 - th1

    l20, l21, th2 = model.eta_[3:]
    if l21 > l20:
        l20, l21, th2 = l21, l20, 1.0 - th2

    tilde_k1 = (1.0 - th1) * l10 * np.exp(-l10 * t) + th1 * l11 * np.exp(-l11 * t)
    tilde_k2 = (1.0 - th2) * l20 * np.exp(-l20 * t) + th2 * l21 * np.exp(-l21 * t)
    Z1 = float(np.sum(tilde_k1) * dt)
    Z2 = float(np.sum(tilde_k2) * dt)

    b0 = float(model.beta_[0]) / 100.0
    b1 = float(model.beta_[1]) * dt / (100.0 * Z1)
    b2 = float(model.beta_[2]) * np.sqrt(dt) / (100.0 * np.sqrt(Z2))

    k1_zero = (1.0 - th1) * l10 + th1 * l11
    k2_zero = (1.0 - th2) * l20 + th2 * l21
    k1_l2_sq = (
        (1.0 - th1) ** 2 * l10 / 2.0
        + 2.0 * th1 * (1.0 - th1) * (l10 * l11) / (l10 + l11)
        + th1 ** 2 * l11 / 2.0
    )

    return {
        'beta_0': b0,
        'beta_1': b1,
        'beta_2': b2,
        'lam10': float(l10),
        'lam11': float(l11),
        'theta1': float(th1),
        'lam20': float(l20),
        'lam21': float(l21),
        'theta2': float(th2),
        'Z1': Z1,
        'Z2': Z2,
        'K1_0': float(k1_zero),
        'K2_0': float(k2_zero),
        'K1_L2': float(np.sqrt(k1_l2_sq)),
        'fixed_pt_vol': b0 / (1.0 - b2) if b2 < 1.0 else np.nan,
        'skew_0_theory': 0.5 * b1 * k1_zero,
    }


def smooth_vol_floor(x, vol_min=0.02, eps=0.01, vol_max=3.0):
    dx = x - vol_min
    val = vol_min + 0.5 * (dx + np.sqrt(dx * dx + eps * eps))
    return np.minimum(val, vol_max)


def smooth_vol_floor_deriv(x, vol_min=0.02, eps=0.01):
    dx = x - vol_min
    return float(0.5 * (1.0 + dx / np.sqrt(dx * dx + eps * eps)))


def bs_otm_price(S0, K, T, sigma, is_call):
    sqrt_t = np.sqrt(T)
    d1 = (np.log(S0 / K) + 0.5 * sigma * sigma * T) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    if is_call:
        return float(S0 * norm.cdf(d1) - K * norm.cdf(d2))
    return float(K * norm.cdf(-d2) - S0 * norm.cdf(-d1))


def implied_vol_otm(price, S0, K, T, is_call):
    intrinsic = max(S0 - K, 0.0) if is_call else max(K - S0, 0.0)
    if price <= intrinsic + 1e-12:
        return np.nan
    f_lo = bs_otm_price(S0, K, T, 1e-4, is_call) - price
    f_hi = bs_otm_price(S0, K, T, 5.0, is_call) - price
    if f_lo * f_hi > 0.0:
        return np.nan
    return float(brentq(lambda s: bs_otm_price(S0, K, T, s, is_call) - price, 1e-4, 5.0, xtol=1e-10))


def simulate_4factor_pdv(params, init_state, maturity_days, n_paths=100_000,
                         substeps_per_day=4, vol_min=0.02, vol_eps=0.01,
                         vol_max=3.0, seed=42, store_sample_path=False):
    assert n_paths % 2 == 0, 'n_paths must be even for antithetic variates.'
    half = n_paths // 2
    rng = np.random.default_rng(seed)

    dt = 1.0 / (252.0 * substeps_per_day)
    sqrt_dt = np.sqrt(dt)
    max_days = max(maturity_days)
    total_steps = max_days * substeps_per_day
    target_steps = {d * substeps_per_day: d for d in maturity_days}

    b0, b1, b2 = params['beta_0'], params['beta_1'], params['beta_2']
    l10, l11, th1 = params['lam10'], params['lam11'], params['theta1']
    l20, l21, th2 = params['lam20'], params['lam21'], params['theta2']

    e10, e11 = np.exp(-l10 * dt), np.exp(-l11 * dt)
    e20, e21 = np.exp(-l20 * dt), np.exp(-l21 * dt)
    c10, c11 = (1.0 - e10) / sqrt_dt, (1.0 - e11) / sqrt_dt
    c20, c21 = 1.0 - e20, 1.0 - e21

    log_s = np.zeros(n_paths, dtype=np.float64)
    R10 = np.full(n_paths, init_state['R10'], dtype=np.float64)
    R11 = np.full(n_paths, init_state['R11'], dtype=np.float64)
    R20 = np.full(n_paths, init_state['R20'], dtype=np.float64)
    R21 = np.full(n_paths, init_state['R21'], dtype=np.float64)

    step_1m = 21 * substeps_per_day
    int_var_1m = np.zeros(n_paths, dtype=np.float64)

    snapshots = {}
    sample_trace = None
    if store_sample_path:
        sample_trace = {
            't': np.linspace(0.0, max_days / 252.0, max_days + 1),
            'S': np.empty(max_days + 1),
            'sigma': np.empty(max_days + 1),
            'R1': np.empty(max_days + 1),
            'Sigma': np.empty(max_days + 1),
        }

    floor_hits = 0
    cap_hits = 0

    for step in range(total_steps + 1):
        R1 = (1.0 - th1) * R10 + th1 * R11
        R2 = (1.0 - th2) * R20 + th2 * R21
        Sigma = np.sqrt(np.maximum(R2, 0.0))
        lin = b0 + b1 * R1 + b2 * Sigma
        sigma = smooth_vol_floor(lin, vol_min=vol_min, eps=vol_eps, vol_max=vol_max)

        if step == 0:
            sigma_0 = float(sigma[0])
            lin_0 = float(lin[0])

        if store_sample_path and (step % substeps_per_day == 0):
            idx_d = step // substeps_per_day
            sample_trace['S'][idx_d] = np.exp(log_s[0])
            sample_trace['sigma'][idx_d] = sigma[0]
            sample_trace['R1'][idx_d] = R1[0]
            sample_trace['Sigma'][idx_d] = Sigma[0]

        if step in target_steps:
            snapshots[target_steps[step]] = {'S': np.exp(log_s), 'sigma': sigma.copy()}

        if step == total_steps:
            break

        floor_hits += int(np.sum(lin < vol_min))
        cap_hits += int(np.sum(lin > vol_max))

        if step < step_1m:
            int_var_1m += (sigma * sigma) * dt

        z_half = rng.standard_normal(half)
        Z = np.concatenate([z_half, -z_half])

        sig_sq = sigma * sigma
        log_s += -0.5 * sig_sq * dt + sigma * sqrt_dt * Z
        R10 = e10 * R10 + c10 * sigma * Z
        R11 = e11 * R11 + c11 * sigma * Z
        R20 = e20 * R20 + c20 * sig_sq
        R21 = e21 * R21 + c21 * sig_sq

    total_obs = total_steps * n_paths
    vix_1m_iv = float(np.sqrt(np.mean(int_var_1m) / (21.0 / 252.0)))
    vix_1m_log = float(np.sqrt(max(-2.0 / (21.0 / 252.0) * np.mean(np.log(snapshots[21]['S'])), 0.0)))

    return {
        'snapshots': snapshots,
        'sample_trace': sample_trace,
        'sigma_0': sigma_0,
        'lin_0': lin_0,
        'vix_1m_iv': vix_1m_iv,
        'vix_1m_log': vix_1m_log,
        'floor_hit_pct': 100.0 * floor_hits / total_obs,
        'cap_hit_pct': 100.0 * cap_hits / total_obs,
    }


def extract_smile_and_skew(sim_out, maturity_days):
    summary_rows = []
    smiles = {}

    for d in maturity_days:
        T = d / 252.0
        S_raw = sim_out['snapshots'][d]['S']
        martingale_mean = float(np.mean(S_raw))
        S_T = S_raw / martingale_mean
        S0 = 1.0

        std_T = max(sim_out['sigma_0'] * np.sqrt(T), 0.025)
        k_grid = np.linspace(-2.2 * std_T, 1.5 * std_T, 25)
        dk = min(0.008, 0.12 * std_T)

        iv_grid = []
        for k in k_grid:
            K = np.exp(k)
            is_call = bool(k >= 0.0)
            payoff = np.maximum(S_T - K, 0.0) if is_call else np.maximum(K - S_T, 0.0)
            iv_grid.append(implied_vol_otm(float(np.mean(payoff)), S0, K, T, is_call))
        smiles[d] = (k_grid, np.array(iv_grid))

        iv_atm = implied_vol_otm(float(np.mean(np.maximum(S_T - 1.0, 0.0))), S0, 1.0, T, True)
        K_up, K_dn = np.exp(dk), np.exp(-dk)
        iv_up = implied_vol_otm(float(np.mean(np.maximum(S_T - K_up, 0.0))), S0, K_up, T, True)
        iv_dn = implied_vol_otm(float(np.mean(np.maximum(K_dn - S_T, 0.0))), S0, K_dn, T, False)
        atm_skew = (iv_up - iv_dn) / (2.0 * dk)

        batch_skews = []
        for b in np.array_split(S_T, 20):
            b_adj = b / np.mean(b)
            iv_u_b = implied_vol_otm(float(np.mean(np.maximum(b_adj - K_up, 0.0))), S0, K_up, T, True)
            iv_d_b = implied_vol_otm(float(np.mean(np.maximum(K_dn - b_adj, 0.0))), S0, K_dn, T, False)
            if np.isfinite(iv_u_b) and np.isfinite(iv_d_b):
                batch_skews.append((iv_u_b - iv_d_b) / (2.0 * dk))
        skew_se = float(np.std(batch_skews, ddof=1) / np.sqrt(len(batch_skews))) if len(batch_skews) > 1 else np.nan

        summary_rows.append({
            'Maturity (d)': d,
            'T (yr)': T,
            'E[S_T]/S_0': martingale_mean,
            'ATM IV (%)': 100.0 * iv_atm,
            'ATM Skew S(T)': atm_skew,
            'Skew MC SE': skew_se,
        })

    return pd.DataFrame(summary_rows), smiles


def plot_continuous_pdv_results(sim_calm, df_calm, smiles_calm, df_stress, smiles_stress,
                                skew_0_limit, save_path='pdv_continuous_smile.png'):
    fig, axes = plt.subplots(3, 1, figsize=(8.2, 11.2))

    axA = axes[0]
    tr = sim_calm['sample_trace']
    axA.plot(tr['t'], 100.0 * tr['sigma'], color='#d62728', linewidth=1.35, label=r'Spot Vol $\sigma_t$ (%)')
    axA.plot(tr['t'], 100.0 * tr['Sigma'], color='#ff7f0e', linewidth=1.15, linestyle='--', alpha=0.85,
             label=r'Vol Factor $\Sigma_t$ (%)')
    axA.set_xlabel('Time $t$ (years)', fontsize=10.5)
    axA.set_ylabel('Annualized Volatility (%)', color='#b2182b', fontsize=10.5)
    axA.tick_params(axis='y', labelcolor='#b2182b')
    axA.set_title('(A) Simulated 4-Factor PDV Sample Path', fontsize=12, fontweight='bold')
    axA.grid(True, alpha=0.28)

    axA2 = axA.twinx()
    axA2.plot(tr['t'], 100.0 * tr['S'], color='#1f77b4', linewidth=1.15, alpha=0.75, label=r'Spot $S_t$ ($S_0=100$)')
    axA2.set_ylabel('Simulated Spot Index ($S_0 = 100$)', color='#1f77b4', fontsize=10.5)
    axA2.tick_params(axis='y', labelcolor='#1f77b4')
    axA2.grid(False)

    h1, l1 = axA.get_legend_handles_labels()
    h2, l2 = axA2.get_legend_handles_labels()
    axA.legend(h1 + h2, l1 + l2, loc='upper left', fontsize=9.0, framealpha=0.92)

    axB = axes[1]
    plot_mats = [(5, '1W', '#1f77b4'), (21, '1M', '#2ca02c'), (63, '3M', '#ff7f0e'), (252, '1Y', '#9467bd')]
    for d, lbl, col in plot_mats:
        k_c, iv_c = smiles_calm[d]
        axB.plot(k_c, 100.0 * iv_c, color=col, linewidth=1.6, label=f'{lbl} (Calm)')
    for d, lbl, col in plot_mats:
        k_s, iv_s = smiles_stress[d]
        axB.plot(k_s, 100.0 * iv_s, color=col, linewidth=1.4, linestyle='--', alpha=0.88, label=f'{lbl} (Stressed)')

    axB.axvline(0.0, color='black', linestyle=':', linewidth=0.9, alpha=0.6)
    axB.set_xlim(-0.22, 0.14)
    axB.set_xlabel(r'Log-Moneyness $k = \ln(K / S_0)$', fontsize=10.5)
    axB.set_ylabel('Black–Scholes Implied Vol (%)', fontsize=10.5)
    axB.set_title('(B) Simulated SPX Implied Volatility Smiles', fontsize=12, fontweight='bold')
    axB.grid(True, alpha=0.28)
    axB.legend(loc='upper right', fontsize=8.8, ncol=2, framealpha=0.92)

    axC = axes[2]
    T_vals = df_calm['T (yr)'].values
    abs_skew_c = np.abs(df_calm['ATM Skew S(T)'].values)
    abs_skew_s = np.abs(df_stress['ATM Skew S(T)'].values)

    slope_c, intercept_c = np.polyfit(np.log(T_vals), np.log(abs_skew_c), 1)
    gamma_fit = -slope_c
    fit_curve = np.exp(intercept_c) * (T_vals ** slope_c)

    axC.loglog(T_vals, abs_skew_c, 'o-', color='#1b9e3e', linewidth=1.7, markersize=5.5, label='Calm Regime (MC)')
    axC.loglog(T_vals, abs_skew_s, 's--', color='#d95f02', linewidth=1.4, markersize=5.0, label='Stressed Regime (MC)')
    axC.loglog(T_vals, fit_curve, ':', color='#222222', linewidth=1.5,
               label=rf'Power-law fit $\propto T^{{-{gamma_fit:.2f}}}$')
    axC.axhline(abs(skew_0_limit), color='#7570b3', linestyle='-.', linewidth=1.3,
                label=rf'Analytic limit $|\mathcal{{S}}(0^+)|={abs(skew_0_limit):.2f}$')

    axC.set_xlabel('Maturity $T$ (years, log scale)', fontsize=10.5)
    axC.set_ylabel(r'ATM Skew Magnitude $|\mathcal{S}(T)|$ (log scale)', fontsize=10.5)
    axC.set_title('(C) ATM Skew Term Structure', fontsize=12, fontweight='bold')
    axC.grid(True, which='both', alpha=0.25)
    axC.legend(loc='lower left', fontsize=9.0, framealpha=0.92)

    plt.tight_layout(h_pad=1.8)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return gamma_fit


if __name__ == '__main__':
    pd.set_option('display.max_columns', 20)
    pd.set_option('display.width', 140)

    ohlc, vix = download_spx_and_vix('1996-01-01', '2026-05-15')
    O, H, L, C = ohlc['Open'], ohlc['High'], ohlc['Low'], ohlc['Close']
    var_gk_tot = (np.log(O / C.shift(1)) ** 2) + np.maximum(
        0.5 * (np.log(H / L) ** 2) - (2.0 * np.log(2.0) - 1.0) * (np.log(C / O) ** 2), 0.0
    )
    rv_next = np.maximum(100.0 * np.sqrt(252.0 * var_gk_tot.shift(-1)), 0.1)
    ret_simple = C.pct_change()

    lagged = pd.concat([ret_simple.shift(i) for i in range(1000)], axis=1)
    df_rv = pd.concat([lagged, rv_next.rename('target')], axis=1).dropna().loc[:'2022-12-31']
    df_vix = pd.concat([lagged, vix.rename('target')], axis=1).dropna().loc[:'2022-12-31']

    m_rv = BaselinePDVEstimator(kernel_type='2exp').fit(df_rv.iloc[:, :-1].values, df_rv['target'].values)
    m_vix = BaselinePDVEstimator(kernel_type='2exp').fit(df_vix.iloc[:, :-1].values, df_vix['target'].values)

    p_rv = extract_continuous_2exp_params(m_rv)
    p_vix = extract_continuous_2exp_params(m_vix)

    comp_df = pd.DataFrame([
        {'Calibration Target': 'Next-Day RV (GK-tot)', **p_rv},
        {'Calibration Target': 'VIX Index', **p_vix},
    ])
    cols = ['Calibration Target', 'beta_0', 'beta_1', 'beta_2', 'lam10', 'lam11', 'theta1',
            'lam20', 'lam21', 'theta2', 'K1_0', 'fixed_pt_vol', 'skew_0_theory']
    print('\nContinuous-time 2exp parameters:')
    print(comp_df[cols].to_string(index=False, float_format=lambda v: f'{v:.4f}'))

    maturity_days = [5, 10, 21, 42, 63, 126, 252]
    sig_eq = p_rv['fixed_pt_vol']
    calm_init = {'R10': 0.0, 'R11': 0.0, 'R20': sig_eq ** 2, 'R21': sig_eq ** 2}
    stress_init = {'R10': -1.5, 'R11': -0.5, 'R20': 0.35 ** 2, 'R21': 0.25 ** 2}

    sim_calm = simulate_4factor_pdv(
        p_rv, calm_init, maturity_days, n_paths=100_000, substeps_per_day=4,
        seed=42, store_sample_path=True,
    )
    sim_stress = simulate_4factor_pdv(
        p_rv, stress_init, maturity_days, n_paths=100_000, substeps_per_day=4,
        seed=123, store_sample_path=False,
    )

    df_calm, smiles_calm = extract_smile_and_skew(sim_calm, maturity_days)
    df_stress, smiles_stress = extract_smile_and_skew(sim_stress, maturity_days)

    skew_0_eff = smooth_vol_floor_deriv(sim_calm['lin_0']) * p_rv['skew_0_theory']
    gamma_fit = plot_continuous_pdv_results(
        sim_calm, df_calm, smiles_calm, df_stress, smiles_stress,
        skew_0_limit=skew_0_eff, save_path='pdv_continuous_smile.png',
    )

    print(f"\nCalm (sigma_0={100 * sim_calm['sigma_0']:.2f}%, floor hits={sim_calm['floor_hit_pct']:.4f}%):")
    print(df_calm.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    print(f"\nStressed (sigma_0={100 * sim_stress['sigma_0']:.2f}%, floor hits={sim_stress['floor_hit_pct']:.4f}%):")
    print(df_stress.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    print(f'\nAnalytic S(0+) = {skew_0_eff:.4f} | Power-law skew exponent = -{gamma_fit:.3f}')
