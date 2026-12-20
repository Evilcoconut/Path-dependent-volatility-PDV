import warnings
import numpy as np
from scipy.optimize import curve_fit, least_squares
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y


class TRVarProVolEstimatorWF(BaseEstimator, RegressorMixin):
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

    def _taylor_ridge_initialization(self, X, y):
        max_lags = X.shape[1]
        X_taylor = np.hstack([X, X ** 2])
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_taylor)

        ridge = RidgeCV(alphas=self.ridge_alphas, fit_intercept=True)
        ridge.fit(X_scaled, y)
        self.ridge_pred_ = ridge.predict(X_scaled)

        safe_scale = np.where(scaler.scale_ == 0, 1.0, scaler.scale_)
        coef = ridge.coef_ / safe_scale
        self.ridge_pred_coef_ = coef.copy()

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

    def _update_design_matrix(self, eta, X, X_sq, D):
        p = self.n_params_per_kernel
        K_1 = self.kernel_func(self.timestamps_, *eta[:p])
        K_2 = self.kernel_func(self.timestamps_, *eta[p:])
        D[:, 1] = (X @ K_1) * self.dt
        D[:, 2] = np.sqrt(np.maximum((X_sq @ K_2) * self.dt, 0.0))

    def _solve_linear(self, D, y):
        return np.linalg.solve(D.T @ D + np.eye(D.shape[1]) * self.tol, D.T @ y)

    def _projected_residuals(self, eta, X, X_sq, y, D):
        self._update_design_matrix(eta, X, X_sq, D)
        beta = self._solve_linear(D, y)
        return y - (D @ beta)

    def fit(self, X, y, init_eta=None):
        X, y = check_X_y(X, y)
        n_samples, self.n_features_in_ = X.shape
        self.timestamps_ = (np.arange(self.n_features_in_) + 1) * self.dt
        X_sq = X ** 2

        D_buf = np.empty((n_samples, 3))
        D_buf[:, 0] = 1.0

        eta0 = init_eta.copy() if init_eta is not None else self._taylor_ridge_initialization(X, y)
        self.eta_initial_ = eta0.copy()

        res = least_squares(
            self._projected_residuals,
            x0=eta0,
            args=(X, X_sq, y, D_buf),
            method='trf',
            bounds=(self.bounds[0] * 2, self.bounds[1] * 2),
            ftol=self.tol,
            xtol=self.tol,
        )

        self.eta_ = res.x
        self._update_design_matrix(self.eta_, X, X_sq, D_buf)
        self.beta_, _, _, _ = np.linalg.lstsq(D_buf, y, rcond=None)
        return self

    def predict(self, X):
        check_is_fitted(self, ['eta_', 'beta_', 'timestamps_', 'n_features_in_'])
        X = check_array(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X.shape[1]}.")

        D = np.empty((X.shape[0], 3))
        D[:, 0] = 1.0
        self._update_design_matrix(self.eta_, X, X ** 2, D)
        return D @ self.beta_
