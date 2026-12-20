import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.metrics import mean_squared_error, r2_score

from Mixmethods_wf import TRVarProVolEstimatorWF

KERNELS = ['1exp', '2exp', '3exp', 'powerlaw', 'ts_powerlaw', 'gamma']


def load_data(start='1996-01-01', end='2026-05-15', max_lags=1000):
    spx = yf.download('^GSPC', start=start, end=end, progress=False)['Close'].squeeze()
    vix = yf.download('^VIX', start=start, end=end, progress=False)['Close'].squeeze()
    ret = spx.pct_change()
    lagged = pd.concat([ret.shift(i) for i in range(max_lags)], axis=1)
    return pd.concat([lagged, vix.rename('target')], axis=1).dropna()


def run_walkforward(data, window_type='rolling', rolling_length=252 * 10, retrain_step=126):
    init_df = data.loc[:'2022-12-31']
    stream_df = data.loc['2023-01-01':]

    X_init, y_init = init_df.iloc[:, :-1].values, init_df['target'].values
    X_stream, y_stream = stream_df.iloc[:, :-1].values, stream_df['target'].values
    test_dates = stream_df.index

    results = []
    wf_preds = {}
    static_preds = {}
    retrain_dates = []

    for k in KERNELS:
        model = TRVarProVolEstimatorWF(kernel_type=k, dt=1 / 252)

        if window_type == 'rolling' and len(X_init) > rolling_length:
            X_fit0, y_fit0 = X_init[-rolling_length:], y_init[-rolling_length:]
        else:
            X_fit0, y_fit0 = X_init, y_init

        model.fit(X_fit0, y_fit0)
        pred_init = model.predict(X_fit0)
        train_rmse = np.sqrt(mean_squared_error(y_fit0, pred_init))
        train_r2 = r2_score(y_fit0, pred_init)

        static_pred = model.predict(X_stream)
        static_preds[k] = static_pred
        static_r2 = r2_score(y_stream, static_pred)

        oos_chunks = []
        curr_retrain_dates = []
        last_eta = model.eta_.copy()

        for start_idx in range(0, len(X_stream), retrain_step):
            end_idx = min(start_idx + retrain_step, len(X_stream))

            if start_idx > 0:
                curr_retrain_dates.append(test_dates[start_idx])
                X_avail = np.vstack([X_init, X_stream[:start_idx]])
                y_avail = np.concatenate([y_init, y_stream[:start_idx]])

                if window_type == 'rolling' and len(X_avail) > rolling_length:
                    X_avail = X_avail[-rolling_length:]
                    y_avail = y_avail[-rolling_length:]

                model.fit(X_avail, y_avail, init_eta=last_eta)
                last_eta = model.eta_.copy()

            oos_chunks.append(model.predict(X_stream[start_idx:end_idx]))

        retrain_dates = curr_retrain_dates
        pred_test = np.concatenate(oos_chunks)
        wf_preds[k] = pred_test

        test_rmse = np.sqrt(mean_squared_error(y_stream, pred_test))
        test_r2 = r2_score(y_stream, pred_test)

        results.append({
            'Kernel': k,
            'Train-RMSE': round(train_rmse, 4),
            'WF-Test-RMSE': round(test_rmse, 4),
            'Train-R^2': round(train_r2, 3),
            'Static-Test-R^2': round(static_r2, 3),
            'WF-Test-R^2': round(test_r2, 3),
            'R^2 Gain': round(test_r2 - static_r2, 3),
        })

    return pd.DataFrame(results), wf_preds, static_preds, test_dates, y_stream, retrain_dates


def plot_walkforward(summary_df, wf_preds, static_preds, test_dates, y_stream, retrain_dates,
                     save_path='vix_wf.png'):
    best_row = summary_df.loc[summary_df['WF-Test-R^2'].idxmax()]
    best_k = best_row['Kernel']
    wf_vix = wf_preds[best_k]
    static_vix = static_preds[best_k]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), sharex=True, gridspec_kw={'height_ratios': [2, 1]})

    ax1.plot(test_dates, y_stream, label='Actual VIX', color='black', alpha=0.75, linewidth=1.3)
    ax1.plot(test_dates, static_vix, label=f'Static {best_k} (R²={best_row["Static-Test-R^2"]:.3f})',
             color='tab:red', linestyle='--', alpha=0.7)
    ax1.plot(test_dates, wf_vix, label=f'Walk-Forward {best_k} (R²={best_row["WF-Test-R^2"]:.3f})',
             color='tab:blue', linewidth=1.3)
    for d in retrain_dates:
        ax1.axvline(d, color='gray', linestyle=':', alpha=0.5)

    ax1.set_title(f'Out-of-Sample VIX Predictions (2023–2026) — Best Kernel: {best_k}')
    ax1.set_ylabel('VIX Level (Points)')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)

    ax2.plot(test_dates, y_stream - static_vix, label='Static Error', color='tab:red', linestyle='--', alpha=0.5)
    ax2.plot(test_dates, y_stream - wf_vix, label='Walk-Forward Error', color='tab:blue', alpha=0.8)
    ax2.axhline(0, color='black', linewidth=1)
    for i, d in enumerate(retrain_dates):
        ax2.axvline(d, color='gray', linestyle=':', alpha=0.5, label='Retrain Date' if i == 0 else '')

    ax2.set_title('Out-of-Sample Residuals (Actual VIX - Predicted VIX)')
    ax2.set_ylabel('Error (VIX Points)')
    ax2.set_xlabel('Date')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


if __name__ == '__main__':
    data = load_data()

    exp_df, *_ = run_walkforward(data, window_type='expanding', retrain_step=126)
    print('\nWalk-forward (expanding, step=126d):')
    print(exp_df.to_string(index=False))

    roll_df, wf_preds, static_preds, test_dates, y_stream, retrain_dates = run_walkforward(
        data, window_type='rolling', rolling_length=252 * 10, retrain_step=126
    )
    print('\nWalk-forward (rolling 10Y, step=126d):')
    print(roll_df.to_string(index=False))

    plot_walkforward(roll_df, wf_preds, static_preds, test_dates, y_stream, retrain_dates)
