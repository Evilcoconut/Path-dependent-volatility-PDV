import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.metrics import mean_squared_error, r2_score

from Mixmethods import TRVarProVolEstimator

MAX_LAGS = 1000
KERNELS = ['1exp', '2exp', '3exp', 'powerlaw', 'ts_powerlaw', 'gamma']
SPLITS = [
    ('2000-2018 -> 2019-2022', '2018-12-31', '2019-01-01', '2022-05-15'),
    ('2000-2022 -> 2023-2026', '2022-12-31', '2023-01-01', '2026-05-15'),
    ('2000-2018 -> 2019-2026', '2018-12-31', '2019-01-01', '2026-05-15'),
]


def load_data(start='1996-01-01', end='2026-05-15', max_lags=MAX_LAGS):
    spx = yf.download('^GSPC', start=start, end=end, progress=False)['Close'].squeeze()
    vix = yf.download('^VIX', start=start, end=end, progress=False)['Close'].squeeze()
    ret = spx.pct_change()
    lagged = pd.concat([ret.shift(i) for i in range(max_lags)], axis=1)
    return pd.concat([lagged, vix.rename('target')], axis=1).dropna()


def evaluate_split(data, train_end, test_start, test_end):
    train = data.loc[:train_end]
    test = data.loc[test_start:test_end]
    X_train, y_train = train.iloc[:, :-1].values, train['target'].values
    X_test, y_test = test.iloc[:, :-1].values, test['target'].values

    rows = []
    for k in KERNELS:
        model = TRVarProVolEstimator(kernel_type=k, dt=1 / 252)
        model.fit(X_train, y_train)

        pred_train = model.predict(X_train)
        pred_test = model.predict(X_test)

        train_rmse = np.sqrt(mean_squared_error(y_train, pred_train))
        test_rmse = np.sqrt(mean_squared_error(y_test, pred_test))
        train_r2 = r2_score(y_train, pred_train)
        test_r2 = r2_score(y_test, pred_test)

        rows.append({
            'Kernel': k,
            'Train-RMSE': round(train_rmse, 3),
            'Test-RMSE': round(test_rmse, 3),
            'RMSE ratio': round(test_rmse / train_rmse, 3),
            'Train-R^2': round(train_r2, 3),
            'Test-R^2': round(test_r2, 3),
            'R^2 ratio': round(test_r2 / train_r2, 3),
        })
    return pd.DataFrame(rows)


if __name__ == '__main__':
    data = load_data()
    for label, tr_end, te_start, te_end in SPLITS:
        df = evaluate_split(data, tr_end, te_start, te_end)
        print(f'\n{label}')
        print(df.to_string(index=False))
