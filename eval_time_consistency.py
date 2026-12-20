import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.metrics import mean_squared_error, r2_score

from log_mixmethods import BaselinePDVEstimator


def _download_close(ticker, start, end):
    close = yf.download(ticker, start=start, end=end, progress=False)['Close']
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    return close.squeeze()


def format_summary_latex(summary_df, n_windows, start_year, end_year):
    header = (
        r'Model Specification & Outperformance & Mean $R^2$ & Median $R^2$ & '
        r'$R^2$ Diff & Mean RMSE & RMSE Diff \\ \hline'
    )
    rows = [
        f"{r['Model Specification']} & {r['Outperformance']:.1f}\\% & "
        f"{r['Mean R2']:.3f} & {r['Median R2']:.3f} & {r['R2 Diff']:+.3f} & "
        f"{r['Mean RMSE']:.3f} & {r['RMSE Diff']:+.3f} \\\\ \\hline"
        for _, r in summary_df.iterrows()
    ]
    caption = (
        f'Multi-decade rolling time-consistency summary across {n_windows} rolling '
        f'10-year train / 2-year test windows with test periods ending {start_year}--{end_year} '
        r'(\texttt{2exp} kernel, $J=504$ days, $L=126$ days, $\Delta_{\mathrm{recal}}=5$ days; '
        r'VIX in index points).'
    )
    return '\n'.join([
        r'\begin{table}[htbp]',
        r'\centering',
        r'\small',
        r'\resizebox{\textwidth}{!}{',
        r'\begin{tabular}{|l|r|r|r|r|r|r|}',
        r'\hline',
        header,
        *rows,
        r'\end{tabular}',
        r'}',
        f'\\caption{{{caption}}}',
        r'\label{tab:rolling_time_consistency}',
        r'\end{table}',
    ])


def main():
    spx = _download_close('^GSPC', '1993-01-01', '2026-05-15')
    vix = _download_close('^VIX', '1993-01-01', '2026-05-15')

    ret = spx.pct_change()
    max_lags = 504
    lagged = pd.concat([ret.shift(i) for i in range(max_lags)], axis=1)
    data = pd.concat([lagged, vix.rename('target')], axis=1).dropna().loc['1996-01-01':]

    X_all = data.iloc[:, :-1].values
    y_all = data['target'].values
    dates_all = data.index

    train_len = 10 * 252
    test_len = 2 * 252
    step_size = 21

    kernel_map = [
        ('ts_powerlaw', 'TSPL', 'tab:blue'),
        ('powerlaw', 'PL', 'tab:orange'),
        ('2exp', '2exp', 'tab:green'),
        ('gamma', 'Gamma', 'tab:purple'),
    ]

    window_starts = list(range(0, len(X_all) - train_len - test_len + 1, step_size))
    n_windows = len(window_starts)

    history = {
        label: {
            k: [] for k in (
                'train_end', 'test_end', 'train_rmse', 'train_r2',
                'static_test_rmse', 'static_test_r2',
                'roll_test_rmse', 'roll_test_r2',
                'oracle_test_rmse', 'oracle_test_r2',
            )
        }
        for _, label, _ in kernel_map
    }

    for k_code, k_label, _ in kernel_map:
        print(f'Running {k_label} ({n_windows} windows)...')
        prev_eta = None

        for start_idx in window_starts:
            tr_end = start_idx + train_len
            te_end = tr_end + test_len

            X_tr, y_tr = X_all[start_idx:tr_end], y_all[start_idx:tr_end]
            X_te, y_te = X_all[tr_end:te_end], y_all[tr_end:te_end]

            model = BaselinePDVEstimator(kernel_type=k_code, dt=1 / 252, tol=1e-8)
            model.fit(X_tr, y_tr, init_eta=prev_eta)
            prev_eta = model.eta_.copy()

            pred_tr = model.predict(X_tr)
            pred_st = model.predict(X_te)
            pred_rb = model.predict_rolling(
                X_te, y_te, lookback=126, recal_step=5, recency_decay=1.5, prior_strength=0.05,
            )
            pred_or = pred_st + (np.mean(y_te) - np.mean(pred_st))

            h = history[k_label]
            h['train_end'].append(dates_all[tr_end - 1])
            h['test_end'].append(dates_all[te_end - 1])
            h['train_rmse'].append(float(np.sqrt(mean_squared_error(y_tr, pred_tr))))
            h['train_r2'].append(float(r2_score(y_tr, pred_tr)))
            h['static_test_rmse'].append(float(np.sqrt(mean_squared_error(y_te, pred_st))))
            h['static_test_r2'].append(float(r2_score(y_te, pred_st)))
            h['roll_test_rmse'].append(float(np.sqrt(mean_squared_error(y_te, pred_rb))))
            h['roll_test_r2'].append(float(r2_score(y_te, pred_rb)))
            h['oracle_test_rmse'].append(float(np.sqrt(mean_squared_error(y_te, pred_or))))
            h['oracle_test_r2'].append(float(r2_score(y_te, pred_or)))

    def summarize_kernel(k_label):
        h = history[k_label]
        st_r2, rb_r2, or_r2 = map(np.asarray, (h['static_test_r2'], h['roll_test_r2'], h['oracle_test_r2']))
        st_rm, rb_rm, or_rm = map(np.asarray, (h['static_test_rmse'], h['roll_test_rmse'], h['oracle_test_rmse']))
        return pd.DataFrame([
            {
                'Model Specification': 'Baseline (Static)',
                'Outperformance': 0.0,
                'Mean R2': float(np.mean(st_r2)),
                'Median R2': float(np.median(st_r2)),
                'R2 Diff': 0.0,
                'Mean RMSE': float(np.mean(st_rm)),
                'RMSE Diff': 0.0,
            },
            {
                'Model Specification': 'Baseline + Rolling-beta',
                'Outperformance': 100.0 * float(np.mean(rb_rm < st_rm)),
                'Mean R2': float(np.mean(rb_r2)),
                'Median R2': float(np.median(rb_r2)),
                'R2 Diff': float(np.mean(rb_r2) - np.mean(st_r2)),
                'Mean RMSE': float(np.mean(rb_rm)),
                'RMSE Diff': float(np.mean(rb_rm) - np.mean(st_rm)),
            },
            {
                'Model Specification': 'Oracle Demeaned beta_0',
                'Outperformance': 100.0 * float(np.mean(or_rm < st_rm)),
                'Mean R2': float(np.mean(or_r2)),
                'Median R2': float(np.median(or_r2)),
                'R2 Diff': float(np.mean(or_r2) - np.mean(st_r2)),
                'Mean RMSE': float(np.mean(or_rm)),
                'RMSE Diff': float(np.mean(or_rm) - np.mean(st_rm)),
            },
        ])

    summary_2exp = summarize_kernel('2exp')
    print('\n2exp summary:')
    print(summary_2exp.to_string(index=False, float_format=lambda v: f'{v:.3f}'))

    all_rows = []
    for _, k_label, _ in kernel_map:
        sub = summarize_kernel(k_label)
        st, rb = sub.iloc[0], sub.iloc[1]
        all_rows.append({
            'Kernel': k_label,
            'Win %': rb['Outperformance'],
            'Static Mean R2': st['Mean R2'],
            'Roll Mean R2': rb['Mean R2'],
            'R2 Diff': rb['R2 Diff'],
            'Static Mean RMSE': st['Mean RMSE'],
            'Roll Mean RMSE': rb['Mean RMSE'],
            'RMSE Diff': rb['RMSE Diff'],
        })
    print('\nAll kernels (static vs rolling-beta):')
    print(pd.DataFrame(all_rows).to_string(index=False, float_format=lambda v: f'{v:.3f}'))

    h2 = history['2exp']
    diag = pd.DataFrame({
        'test_end': h2['test_end'],
        'static_r2': h2['static_test_r2'],
        'roll_r2': h2['roll_test_r2'],
        'oracle_r2': h2['oracle_test_r2'],
        'static_rmse': h2['static_test_rmse'],
        'roll_rmse': h2['roll_test_rmse'],
    })
    diag['year'] = pd.to_datetime(diag['test_end']).dt.year
    worst = diag.loc[diag.groupby('year')['static_r2'].idxmin()]
    print('\n2exp worst static R^2 by test-end year:')
    print(worst[['test_end', 'static_r2', 'roll_r2', 'oracle_r2', 'static_rmse', 'roll_rmse']]
          .to_string(index=False, float_format=lambda v: f'{v:.3f}'))

    first_yr = dates_all[window_starts[0] + train_len + test_len - 1].year
    last_yr = dates_all[window_starts[-1] + train_len + test_len - 1].year
    latex_df = summary_2exp.iloc[:2].copy()
    latex_df.loc[latex_df['Model Specification'] == 'Baseline + Rolling-beta',
                 'Model Specification'] = r'Baseline + Rolling-$\beta$'
    print('\n' + format_summary_latex(latex_df, n_windows, first_yr, last_yr))

    def plot_2x2(mode, save_path):
        fig, axes = plt.subplots(2, 2, figsize=(12, 9.5), sharey='row')
        (ax_tr_rm, ax_te_rm), (ax_tr_r2, ax_te_r2) = axes
        rm_key, r2_key = f'{mode}_test_rmse', f'{mode}_test_r2'

        all_rm, all_r2 = [], []
        for _, k_label, color in kernel_map:
            h = history[k_label]
            ax_tr_rm.plot(h['train_end'], h['train_rmse'], label=k_label, color=color, linewidth=1.1)
            ax_te_rm.plot(h['test_end'], h[rm_key], label=k_label, color=color, linewidth=1.1)
            ax_tr_r2.plot(h['train_end'], h['train_r2'], label=k_label, color=color, linewidth=1.1)
            ax_te_r2.plot(h['test_end'], h[r2_key], label=k_label, color=color, linewidth=1.1)
            all_rm.extend(h['train_rmse'] + h[rm_key])
            all_r2.extend(h['train_r2'] + h[r2_key])

        ax_tr_rm.set_title('Train RMSE by Kernel', fontsize=12)
        ax_te_rm.set_title('Test RMSE by Kernel', fontsize=12)
        ax_tr_r2.set_title('Train $R^2$ by Kernel', fontsize=12)
        ax_te_r2.set_title('Test $R^2$ by Kernel', fontsize=12)

        ax_tr_rm.set_ylabel('RMSE (VIX Points)')
        ax_tr_r2.set_ylabel(r'$R^2$')
        ax_tr_r2.set_xlabel('End of train period')
        ax_te_r2.set_xlabel('End of test period')

        ax_tr_rm.set_ylim(max(0.0, np.floor((min(all_rm) - 0.25) * 2.0) / 2.0),
                          np.ceil((max(all_rm) + 0.35) * 2.0) / 2.0)
        ax_tr_r2.set_ylim(np.floor((min(all_r2) - 0.04) * 20.0) / 20.0, 1.02)

        for ax in axes.flat:
            ax.grid(True, alpha=0.25)
        ax_tr_r2.legend(title='Kernel', loc='lower right', framealpha=0.95)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)

    plot_2x2('static', 'figure2_time_consistency_static.png')
    plot_2x2('roll', 'figure_time_consistency_rolling_beta.png')

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 7.2), sharex=True)
    te_dates = h2['test_end']

    ax1.plot(te_dates, h2['static_test_r2'], label='Baseline (Static)', color='tab:orange', linewidth=1.3)
    ax1.plot(te_dates, h2['roll_test_r2'], label=r'Baseline + Rolling-$\beta$', color='tab:green', linewidth=1.4)
    ax1.set_ylabel(r'Out-of-Sample Test $R^2$')
    ax1.set_title(r'Multi-Decade Rolling Time-Consistency (2exp, 10Y Train / 2Y Test, $J=504$)')
    r2_lo = np.floor((min(min(h2['static_test_r2']), min(h2['roll_test_r2'])) - 0.05) * 20.0) / 20.0
    ax1.set_ylim(r2_lo, 1.02)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc='lower left', framealpha=0.95)

    ax2.plot(te_dates, h2['static_test_rmse'], label='Baseline (Static)', color='tab:orange', linewidth=1.3)
    ax2.plot(te_dates, h2['roll_test_rmse'], label=r'Baseline + Rolling-$\beta$', color='tab:green', linewidth=1.4)
    ax2.set_ylabel('Out-of-Sample Test RMSE (VIX Points)')
    ax2.set_xlabel('End of 2-year test period')
    rm_lo = max(0.0, np.floor((min(min(h2['static_test_rmse']), min(h2['roll_test_rmse'])) - 0.25) * 2.0) / 2.0)
    rm_hi = np.ceil((max(max(h2['static_test_rmse']), max(h2['roll_test_rmse'])) + 0.35) * 2.0) / 2.0
    ax2.set_ylim(rm_lo, rm_hi)
    ax2.grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig('figure_sec622_2exp_comparison.png', dpi=300, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
