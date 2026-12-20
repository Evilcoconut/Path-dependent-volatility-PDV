import pandas as pd
import yfinance as yf

from log_mixmethods import plot_vix_model_comparison, run_all_kernels_benchmark

if __name__ == '__main__':
    spx = yf.download('^GSPC', start='1996-01-01', end='2026-05-15', progress=False)['Close'].squeeze()
    vix = yf.download('^VIX', start='1996-01-01', end='2026-05-15', progress=False)['Close'].squeeze()

    ret = spx.pct_change()
    lagged = pd.concat([ret.shift(i) for i in range(1000)], axis=1)
    data = pd.concat([lagged, vix.rename('target')], axis=1).dropna()

    train = data.loc[:'2022-12-31']
    test = data.loc['2023-01-01':]
    X_train, y_train = train.iloc[:, :-1].values, train['target'].values
    X_test, y_test = test.iloc[:, :-1].values, test['target'].values

    metrics_df, family_tables, vs_base_tables, _ = run_all_kernels_benchmark(
        X_train, y_train, X_test, y_test,
        lookback=126,
        recal_step=5,
        recency_decay=1.5,
        prior_strength=0.05,
    )

    pd.set_option('display.max_columns', 20)
    pd.set_option('display.width', 140)

    for fam_name, tbl in family_tables.items():
        print(f'\n{fam_name} (Static vs Rolling-beta):')
        print(tbl.to_string(index=False, float_format=lambda v: f'{v:.3f}'))

    for var_name, tbl in vs_base_tables.items():
        print(f'\n{var_name} vs Baseline (Static):')
        print(tbl.to_string(index=False, float_format=lambda v: f'{v:.3f}'))

    plot_vix_model_comparison(metrics_df, rmse_unit='VIX Points', save_path='vix_model_comparison.png')
