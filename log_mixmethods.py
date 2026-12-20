import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, least_squares
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y


def _rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


class _BasePDVEstimator(BaseEstimator, RegressorMixin):
    def __init__(self, kernel_type='2exp', dt=1 / 252,
                 ridge_alphas=(0.1, 1.0, 10.0, 100.0),
                 max_lambda=500.0, tol=1e-8, maxfev=2000):
        self.kernel_type = kernel_type
        self.dt = dt
        self.ridge_alphas = ridge_alphas
        self.max_lambda = max_lambda
        self.tol = tol
        self.maxfev = maxfev
        self._setup_kernel()

    def _setup_kernel(self):
        configs = {
            '1exp': (self._1exp_kernel, 1, ([0.0], [np.inf]), [10.0]),
            '2exp': (self._2exp_kernel, 3, ([0.0, 0.0, 0.0], [np.inf, np.inf, 1.0]), [60.0, 10.0, 0.5]),
            '3exp': (self._3exp_kernel, 5, ([0.0, 0.0, 0.0, 0.0, 0.0], [np.inf, np.inf, np.inf, 1.0, 1.0]), [60.0, 10.0, 2.0, 0.5, 0.5]),
            'powerlaw': (self._powerlaw_kernel, 1, ([0.0], [np.inf]), [0.5]),
            'ts_powerlaw': (self._ts_powerlaw_kernel, 2, ([0.0, 0.0], [np.inf, np.inf]), [0.5, 0.01]),
            'gamma': (self._gamma_kernel, 2, ([0.0, 0.0], [np.inf, np.inf]), [0.5, 5.0]),
        }
        if self.kernel_type not in configs:
            raise ValueError(f"Unknown kernel_type: {self.kernel_type}")
        self.kernel_func, self.n_params_per_kernel, self.bounds, self.fallback = configs[self.kernel_type]

    def _1exp_kernel(self, t, lam):
        lam = min(max(lam, 0.0), self.max_lambda)
        k = np.exp(-lam * t)
        return k / (np.sum(k) * self.dt + self.tol)

    def _2exp_kernel(self, t, lam0, lam1, theta):
        lam0 = min(max(lam0, 0.0), self.max_lambda)
        lam1 = min(max(lam1, 0.0), self.max_lambda)
        k = (1 - theta) * lam0 * np.exp(-lam0 * t) + theta * lam1 * np.exp(-lam1 * t)
        return k / (np.sum(k) * self.dt + self.tol)

    def _3exp_kernel(self, t, lam0, lam1, lam2, theta0, theta1):
        lam0 = min(max(lam0, 0.0), self.max_lambda)
        lam1 = min(max(lam1, 0.0), self.max_lambda)
        lam2 = min(max(lam2, 0.0), self.max_lambda)
        k = (
            (1 - theta0) * lam0 * np.exp(-lam0 * t)
            + theta0 * (1 - theta1) * lam1 * np.exp(-lam1 * t)
            + theta0 * theta1 * lam2 * np.exp(-lam2 * t)
        )
        return k / (np.sum(k) * self.dt + self.tol)

    def _powerlaw_kernel(self, t, alpha):
        k = np.maximum(t, 1e-6) ** (-alpha)
        return k / (np.sum(k) * self.dt + self.tol)

    def _ts_powerlaw_kernel(self, t, alpha, delta):
        k = (t + max(delta, 1e-6)) ** (-alpha)
        return k / (np.sum(k) * self.dt + self.tol)

    def _gamma_kernel(self, t, alpha, lam):
        t_safe = np.maximum(t, 1e-6)
        lam = min(max(lam, 0.0), self.max_lambda)
        k = (t_safe ** -alpha) * np.exp(-lam * t_safe)
        return k / (np.sum(k) * self.dt + self.tol)

    def _taylor_ridge_initialization(self, X, y_target):
        max_lags = X.shape[1]
        X_taylor = np.hstack([X, X ** 2])
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_taylor)

        ridge = RidgeCV(alphas=self.ridge_alphas, fit_intercept=True)
        ridge.fit(X_scaled, y_target)

        safe_scale = np.where(scaler.scale_ == 0, 1.0, scaler.scale_)
        coef = ridge.coef_ / safe_scale

        coef_1 = np.maximum(-coef[:max_lags], 0.0)
        coef_2 = np.maximum(coef[max_lags:], 0.0)
        coef_1 /= (np.sum(coef_1) * self.dt + self.tol)
        coef_2 /= (np.sum(coef_2) * self.dt + self.tol)

        self.empirical_w1_ = coef_1.copy()
        self.empirical_w2_ = coef_2.copy()

        try:
            p1, _ = curve_fit(self.kernel_func, self.timestamps_, coef_1,
                              p0=self.fallback, bounds=self.bounds, maxfev=self.maxfev)
            p2, _ = curve_fit(self.kernel_func, self.timestamps_, coef_2,
                              p0=self.fallback, bounds=self.bounds, maxfev=self.maxfev)
            return np.concatenate([p1, p2])
        except RuntimeError:
            warnings.warn(f"curve_fit failed for {self.kernel_type}; falling back to defaults.")
            return np.concatenate([self.fallback, self.fallback])

    def _solve_linear(self, D, y_target):
        return np.linalg.solve(D.T @ D + np.eye(D.shape[1]) * self.tol, D.T @ y_target)

    def _projected_residuals(self, eta, X, X_sq, y_target, D):
        self._update_design_matrix(eta, X, X_sq, D)
        beta = self._solve_linear(D, y_target)
        return y_target - (D @ beta)

    @property
    def _n_design_cols(self):
        raise NotImplementedError

    def _transform_target(self, y):
        return np.asarray(y, dtype=float)

    def _update_design_matrix(self, eta, X, X_sq, D):
        raise NotImplementedError

    def _post_fit(self, D_buf, y_target):
        pass

    def _predict_from_design(self, D, beta=None, smearing=None):
        return D @ (self.beta_ if beta is None else beta)

    def _build_rolling_prior(self, G, n_window, prior_strength):
        k = G.shape[0]
        P = np.zeros((k, k))
        if prior_strength > 0.0:
            diag_G = np.maximum(np.diag(G), 1e-8)
            P[1:, 1:] = np.diag(prior_strength * diag_G[1:])
        return P

    def _local_smearing(self, D_rec, y_rec, w, beta_local, update_smearing):
        return 1.0

    def fit(self, X, y, init_eta=None):
        self._setup_kernel()
        X, y = check_X_y(X, y)
        y_target = self._transform_target(y)

        n_samples, self.n_features_in_ = X.shape
        self.timestamps_ = (np.arange(self.n_features_in_) + 1) * self.dt
        X_sq = X ** 2

        D_buf = np.empty((n_samples, self._n_design_cols))
        D_buf[:, 0] = 1.0

        if init_eta is not None:
            eta0 = np.asarray(init_eta, dtype=float).copy()
        else:
            eta0 = self._taylor_ridge_initialization(X, y_target)
        self.eta_initial_ = eta0.copy()

        res = least_squares(
            self._projected_residuals,
            x0=eta0,
            args=(X, X_sq, y_target, D_buf),
            method='trf',
            bounds=(self.bounds[0] * 2, self.bounds[1] * 2),
            ftol=self.tol,
            xtol=self.tol,
        )

        self.eta_ = res.x
        self._update_design_matrix(self.eta_, X, X_sq, D_buf)
        self.beta_, _, _, _ = np.linalg.lstsq(D_buf, y_target, rcond=None)
        self._post_fit(D_buf, y_target)

        self.D_train_ = D_buf.copy()
        self.y_target_train_ = y_target.copy()
        self.train_gram_diag_ = np.sum(D_buf ** 2, axis=0)
        return self

    def _build_design(self, X):
        check_is_fitted(self, ['eta_', 'beta_', 'timestamps_', 'n_features_in_'])
        X = check_array(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X.shape[1]}.")
        D = np.empty((X.shape[0], self._n_design_cols))
        D[:, 0] = 1.0
        self._update_design_matrix(self.eta_, X, X ** 2, D)
        return D

    def predict(self, X):
        return self._predict_from_design(self._build_design(X))

    def predict_rolling(self, X, y, lookback=126, recal_step=5, recency_decay=1.5,
                        prior_strength=0.05, freeze_downside=False, update_smearing=False):
        D_test = self._build_design(X)
        y_arr = np.asarray(y, dtype=float)
        n_samples = D_test.shape[0]
        if y_arr.shape != (n_samples,):
            raise ValueError(f"y must have shape ({n_samples},), got {y_arr.shape}.")

        y_test_target = self._transform_target(y_arr)
        D_full = np.vstack([self.D_train_, D_test])
        y_full = np.concatenate([self.y_target_train_, y_test_target])
        init_len = len(self.y_target_train_)

        k = self._n_design_cols
        eye_k = self.tol * np.eye(k)
        oos_preds = np.empty(n_samples)
        rolling_betas = []

        for start_idx in range(0, n_samples, recal_step):
            end_idx = min(start_idx + recal_step, n_samples)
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

            if freeze_downside and isinstance(self, SplitTrendPDVEstimator):
                active = [0, 2, 3]
                y_partial = y_rec - D_rec[:, 1] * self.beta_[1]
                D_act = D_rec[:, active]
                DtW = D_act.T * w
                G_act = DtW @ D_act
                rhs_act = DtW @ y_partial
                P_full = self._build_rolling_prior((D_rec.T * w) @ D_rec, L_curr, prior_strength)
                P_act = P_full[np.ix_(active, active)]
                beta_act = np.linalg.solve(
                    G_act + P_act + self.tol * np.eye(len(active)),
                    rhs_act + P_act @ self.beta_[active],
                )
                beta_local = self.beta_.copy()
                beta_local[active] = beta_act
            else:
                DtW = D_rec.T * w
                G = DtW @ D_rec
                rhs = DtW @ y_rec
                P = self._build_rolling_prior(G, L_curr, prior_strength)
                beta_local = np.linalg.solve(G + P + eye_k, rhs + P @ self.beta_)

            smear_local = self._local_smearing(D_rec, y_rec, w, beta_local, update_smearing)
            oos_preds[start_idx:end_idx] = self._predict_from_design(
                D_test[start_idx:end_idx], beta=beta_local, smearing=smear_local
            )
            rolling_betas.append(beta_local)

        self.rolling_betas_ = np.asarray(rolling_betas)
        return oos_preds


class BaselinePDVEstimator(_BasePDVEstimator):
    @property
    def _n_design_cols(self):
        return 3

    def _update_design_matrix(self, eta, X, X_sq, D):
        p = self.n_params_per_kernel
        K_1 = self.kernel_func(self.timestamps_, *eta[:p])
        K_2 = self.kernel_func(self.timestamps_, *eta[p:])
        D[:, 1] = (X @ K_1) * self.dt
        D[:, 2] = np.sqrt(np.maximum((X_sq @ K_2) * self.dt, 0.0))


class SplitTrendPDVEstimator(_BasePDVEstimator):
    @property
    def _n_design_cols(self):
        return 4

    def _update_design_matrix(self, eta, X, X_sq, D):
        p = self.n_params_per_kernel
        K_1 = self.kernel_func(self.timestamps_, *eta[:p])
        K_2 = self.kernel_func(self.timestamps_, *eta[p:])
        R_1 = (X @ K_1) * self.dt
        D[:, 1] = np.minimum(R_1, 0.0)
        D[:, 2] = np.maximum(R_1, 0.0)
        D[:, 3] = np.sqrt(np.maximum((X_sq @ K_2) * self.dt, 0.0))

    def _build_rolling_prior(self, G, n_window, prior_strength):
        k = G.shape[0]
        P = np.zeros((k, k))
        if prior_strength > 0.0:
            # Floor by scaled training Gram diagonal in case one trend side is empty in window
            scale_ref = (n_window / float(len(self.y_target_train_))) * self.train_gram_diag_
            diag_scale = np.maximum(np.maximum(np.diag(G), scale_ref), 1e-8)
            P[1:, 1:] = np.diag(prior_strength * diag_scale[1:])
        return P


class LogLinearPDVEstimator(_BasePDVEstimator):
    def __init__(self, kernel_type='2exp', dt=1 / 252,
                 ridge_alphas=(0.1, 1.0, 10.0, 100.0),
                 max_lambda=500.0, tol=1e-8, maxfev=2000,
                 use_smearing=True, sigma_eps=1e-12):
        super().__init__(
            kernel_type=kernel_type, dt=dt, ridge_alphas=ridge_alphas,
            max_lambda=max_lambda, tol=tol, maxfev=maxfev,
        )
        self.use_smearing = use_smearing
        self.sigma_eps = sigma_eps

    @property
    def _n_design_cols(self):
        return 3

    def _transform_target(self, y):
        y_arr = np.asarray(y, dtype=float)
        if np.any(y_arr <= 0.0):
            raise ValueError("LogLinearPDVEstimator requires strictly positive targets.")
        return np.log(y_arr)

    def _update_design_matrix(self, eta, X, X_sq, D):
        p = self.n_params_per_kernel
        K_1 = self.kernel_func(self.timestamps_, *eta[:p])
        K_2 = self.kernel_func(self.timestamps_, *eta[p:])
        D[:, 1] = (X @ K_1) * self.dt
        D[:, 2] = np.log(np.sqrt(np.maximum((X_sq @ K_2) * self.dt, self.sigma_eps)))

    def _post_fit(self, D_buf, y_target):
        if self.use_smearing:
            self.smearing_ = float(np.mean(np.exp(y_target - D_buf @ self.beta_)))
        else:
            self.smearing_ = 1.0

    def _local_smearing(self, D_rec, y_rec, w, beta_local, update_smearing):
        if not self.use_smearing:
            return 1.0
        if not update_smearing:
            return self.smearing_
        log_resid = y_rec - (D_rec @ beta_local)
        return float(np.sum(w * np.exp(log_resid)) / np.sum(w))

    def _predict_from_design(self, D, beta=None, smearing=None):
        b = self.beta_ if beta is None else beta
        c = self.smearing_ if smearing is None else smearing
        return c * np.exp(D @ b)


KERNELS = [
    ('powerlaw', 'PL'),
    ('ts_powerlaw', 'TSPL'),
    ('1exp', '1exp'),
    ('2exp', '2exp'),
    ('3exp', '3exp'),
    ('gamma', 'gamma'),
]

MODEL_FAMILIES = [
    ('Baseline', BaselinePDVEstimator),
    ('Split-Trend', SplitTrendPDVEstimator),
    ('Log-Linear', LogLinearPDVEstimator),
]


def run_all_kernels_benchmark(X_train, y_train, X_test, y_test,
                              lookback=126, recal_step=5, recency_decay=1.5,
                              prior_strength=0.05, freeze_downside=False,
                              update_smearing=False):
    records = []
    fitted_models = {}

    for k_key, k_label in KERNELS:
        for fam_name, cls in MODEL_FAMILIES:
            model = cls(kernel_type=k_key)
            model.fit(X_train, y_train)
            fitted_models[(fam_name, k_label)] = model

            pred_tr = model.predict(X_train)
            pred_te_st = model.predict(X_test)
            pred_te_rb = model.predict_rolling(
                X_test, y_test,
                lookback=lookback,
                recal_step=recal_step,
                recency_decay=recency_decay,
                prior_strength=prior_strength,
                freeze_downside=freeze_downside,
                update_smearing=update_smearing,
            )

            tr_rmse = _rmse(y_train, pred_tr)
            tr_r2 = float(r2_score(y_train, pred_tr))

            records.append({
                'Kernel': k_label,
                'Family': fam_name,
                'Variant': f'{fam_name} (Static)',
                'Train-RMSE': tr_rmse,
                'Test-RMSE': _rmse(y_test, pred_te_st),
                'Train-R2': tr_r2,
                'Test-R2': float(r2_score(y_test, pred_te_st)),
            })
            records.append({
                'Kernel': k_label,
                'Family': fam_name,
                'Variant': f'{fam_name} + Roll-β',
                'Train-RMSE': tr_rmse,
                'Test-RMSE': _rmse(y_test, pred_te_rb),
                'Train-R2': tr_r2,
                'Test-R2': float(r2_score(y_test, pred_te_rb)),
            })

    metrics_df = pd.DataFrame(records)

    family_tables = {}
    for fam_name, _ in MODEL_FAMILIES:
        sub_st = metrics_df[metrics_df['Variant'] == f'{fam_name} (Static)'].set_index('Kernel')
        sub_rb = metrics_df[metrics_df['Variant'] == f'{fam_name} + Roll-β'].set_index('Kernel')
        family_tables[fam_name] = pd.DataFrame({
            'Kernel': sub_st.index,
            'Train-RMSE': sub_st['Train-RMSE'].values,
            'Static-Test-RMSE': sub_st['Test-RMSE'].values,
            'Roll-Test-RMSE': sub_rb['Test-RMSE'].values,
            'RMSE Gain': (sub_st['Test-RMSE'] - sub_rb['Test-RMSE']).values,
            'Train-R²': sub_st['Train-R2'].values,
            'Static-Test-R²': sub_st['Test-R2'].values,
            'Roll-Test-R²': sub_rb['Test-R2'].values,
            'R² Gain': (sub_rb['Test-R2'] - sub_st['Test-R2']).values,
        })

    base_st = metrics_df[metrics_df['Variant'] == 'Baseline (Static)'].set_index('Kernel')
    vs_baseline_tables = {}
    for variant in metrics_df['Variant'].unique():
        if variant == 'Baseline (Static)':
            continue
        sub = metrics_df[metrics_df['Variant'] == variant].set_index('Kernel')
        vs_baseline_tables[variant] = pd.DataFrame({
            'Kernel': sub.index,
            'Train-RMSE': sub['Train-RMSE'].values,
            'Base-Test-RMSE': base_st['Test-RMSE'].values,
            'Model-Test-RMSE': sub['Test-RMSE'].values,
            'RMSE Gain': (base_st['Test-RMSE'] - sub['Test-RMSE']).values,
            'Train-R²': sub['Train-R2'].values,
            'Base-Test-R²': base_st['Test-R2'].values,
            'Model-Test-R²': sub['Test-R2'].values,
            'R² Gain': (sub['Test-R2'] - base_st['Test-R2']).values,
        })

    return metrics_df, family_tables, vs_baseline_tables, fitted_models


def format_latex_table(df, caption, label):
    cols = list(df.columns)
    col_spec = '|' + '|'.join(['l'] + ['r'] * (len(cols) - 1)) + '|'
    header = ' & '.join(c.replace('R²', r'$R^2$') for c in cols) + r' \\ \hline'

    rows = []
    for _, row in df.iterrows():
        cells = [str(row[cols[0]])]
        for c in cols[1:]:
            val = float(row[c])
            if 'Gain' in c:
                cells.append(f'{val:+.3f}')
            elif 'RMSE' in c:
                cells.append(f'{val:.2f}')
            else:
                cells.append(f'{val:.3f}')
        rows.append(' & '.join(cells) + r' \\ \hline')

    return '\n'.join([
        r'\begin{table}[htbp]',
        r'\centering',
        f'\\caption{{{caption}}}',
        f'\\label{{{label}}}',
        f'\\begin{{tabular}}{{{col_spec}}}',
        r'\hline',
        header,
        *rows,
        r'\end{tabular}',
        r'\end{table}',
    ])


def plot_vix_model_comparison(metrics_df, rmse_unit='VIX Points', save_path=None):
    kernel_labels = [lbl for _, lbl in KERNELS]
    variants = [
        'Baseline (Static)',
        'Split-Trend (Static)',
        'Log-Linear (Static)',
        'Baseline + Roll-β',
        'Split-Trend + Roll-β',
        'Log-Linear + Roll-β',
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

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.2), sharex=True)
    fig.patch.set_facecolor('#e3eaf6')

    x = np.arange(len(kernel_labels))
    n_var = len(variants)
    bar_width = 0.78 / n_var

    panels = [
        (axes[0, 0], 'Train-RMSE', f'Train RMSE ({rmse_unit})', 'VIX — RMSE'),
        (axes[1, 0], 'Test-RMSE', f'Test RMSE ({rmse_unit})', None),
        (axes[0, 1], 'Train-R2', r'Train $R^2$', r'VIX — $R^2$'),
        (axes[1, 1], 'Test-R2', r'Test $R^2$', None),
    ]

    for ax, col_name, ylabel, title in panels:
        ax.set_facecolor('#c7d6ee')
        ax.grid(axis='y', color='white', linestyle='-', linewidth=0.7, alpha=0.8, zorder=0)
        ax.set_axisbelow(True)

        for spine in ax.spines.values():
            spine.set_edgecolor('#1a1a1a')
            spine.set_linewidth(1.0)

        for j, var in enumerate(variants):
            sub = metrics_df[metrics_df['Variant'] == var].set_index('Kernel')
            vals = [sub.loc[k, col_name] for k in kernel_labels]
            offset = (j - (n_var - 1) / 2.0) * bar_width
            ax.bar(
                x + offset, vals, width=bar_width * 0.94, label=var,
                color=colors[var], hatch=hatches[var],
                edgecolor='#222222' if hatches[var] else 'none',
                linewidth=0.35 if hatches[var] else 0.0, zorder=3,
            )

        ax.set_ylabel(ylabel, fontsize=11)
        if title:
            ax.set_title(title, fontsize=12.5, fontweight='bold', pad=8)

        if 'R2' in col_name:
            min_v = metrics_df[col_name].min()
            ax.set_ylim(max(0.0, np.floor((min_v - 0.08) * 10) / 10), 1.02)
        else:
            max_v = max(metrics_df['Train-RMSE'].max(), metrics_df['Test-RMSE'].max())
            ax.set_ylim(0.0, max_v * 1.18)

    for ax in axes[1, :]:
        ax.set_xticks(x)
        ax.set_xticklabels(kernel_labels, rotation=25, ha='right', fontsize=10.5)
        ax.set_xlabel('Kernel Family', fontsize=11)

    leg = axes[0, 0].legend(
        title='Model', ncol=2, fontsize=8.2, title_fontsize=8.5,
        loc='upper right', frameon=True, facecolor='#d6e1f3', edgecolor='#8aa0c4',
    )
    leg.get_frame().set_alpha(0.92)

    plt.tight_layout(pad=1.6)
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.show()
    return fig, axes
