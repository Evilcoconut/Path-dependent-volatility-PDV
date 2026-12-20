import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import pandas as pd
import yfinance as yf
from sklearn.metrics import r2_score

from Mixmethods import TRVarProVolEstimator

plt.rcParams.update({
    'figure.figsize': (12, 8),
    'lines.linewidth': 1,
    'lines.markersize': 3,
    'legend.fontsize': 20,
    'axes.grid': True,
    'grid.alpha': 0.4,
    'xtick.labelsize': 20,
    'ytick.labelsize': 20,
    'legend.framealpha': 0.4,
    'figure.dpi': 120,
    'axes.labelsize': 25,
    'axes.titlesize': 30,
})


def plot_vix_prediction_test(y_pred, y_target, spx_index, r2_val, figsize=(12, 7.5)):
    fig, ax = plt.subplots(figsize=figsize)

    ax2 = ax.twinx()
    ax2.set_ylabel('SPX', color='b', fontsize=25)
    ax2.tick_params(axis='y', colors='b', labelsize=20)
    ax2.plot(spx_index.index, spx_index.values, color='b', alpha=0.45, linewidth=1.0, linestyle='-.')
    ax2.grid(False)

    ax.set_ylabel('VIX', fontsize=25)
    line_vix, = ax.plot(y_target.index, y_target.values, color='k', linewidth=1.1, label='VIX')
    line_pred, = ax.plot(y_pred.index, y_pred.values, color='r', alpha=0.75, linewidth=1.1, label='Prediction:')

    r2_patch = Patch(facecolor='w', edgecolor='w', label=f'Test $r^2 = {r2_val:.3f}$')
    ax.legend(handles=[line_vix, line_pred, r2_patch], loc='upper left', fontsize=20, framealpha=0.4)

    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    plt.setp(ax.get_xticklabels(), rotation=30, ha='right')
    ax.set_xlabel('')

    plt.tight_layout()
    return fig


if __name__ == '__main__':
    spx = yf.download('^GSPC', start='1996-01-01', end='2026-05-15', progress=False)['Close'].squeeze()
    vix = yf.download('^VIX', start='1996-01-01', end='2026-05-15', progress=False)['Close'].squeeze() / 100.0

    ret = spx.pct_change()
    lagged = pd.concat([ret.shift(i) for i in range(1000)], axis=1)
    data = pd.concat([lagged, vix.rename('target')], axis=1).dropna()

    train = data.loc[:'2018-12-31']
    test = data.loc['2019-01-01':'2022-05-15']
    X_train, y_train = train.iloc[:, :-1].values, train['target'].values
    X_test, y_test = test.iloc[:, :-1].values, test['target'].values

    model = TRVarProVolEstimator(kernel_type='2exp')
    model.fit(X_train, y_train)

    y_pred_test = pd.Series(model.predict(X_test) * 100.0, index=test.index)
    y_true_test = pd.Series(y_test * 100.0, index=test.index)
    spx_test = spx.loc[test.index]

    test_r2 = r2_score(y_true_test, y_pred_test)
    print(f'Test R^2 (2exp): {test_r2:.3f}')

    fig = plot_vix_prediction_test(y_pred_test, y_true_test, spx_test, test_r2)
    fig.savefig('vix_test_2019_2022.png', format='png', bbox_inches='tight', dpi=150)
    plt.show()
