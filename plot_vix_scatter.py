import matplotlib.pyplot as plt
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
    'legend.framealpha': 0.5,
    'figure.dpi': 120,
    'axes.labelsize': 25,
    'axes.titlesize': 30,
})


def plot_pred_vs_true(y_pred, y_target, ax, title=None, r2_text=None, color='r'):
    ax.scatter(y_target, y_pred, alpha=0.4, s=25, color=color)
    lo = min(y_target.min(), y_pred.min())
    hi = max(y_target.max(), y_pred.max())
    ax.plot([lo, hi], [lo, hi], color='k', alpha=0.7, linestyle='--')

    ax.set_ylabel('Predicted VIX', fontsize=25)
    ax.set_xlabel('True VIX', fontsize=25)
    if title:
        ax.set_title(title, fontsize=20, y=-0.2)
    if r2_text:
        ax.text(
            0.5, 0.95, r2_text, transform=ax.transAxes, fontsize=20,
            verticalalignment='top', horizontalalignment='center',
            bbox=dict(facecolor='white', edgecolor='none', alpha=0.6),
        )
    return ax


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

    model = TRVarProVolEstimator(kernel_type='2exp', dt=1 / 252, maxfev=2000, tol=1e-8)
    model.fit(X_train, y_train)

    y_train_pred = model.predict(X_train) * 100.0
    y_train_true = y_train * 100.0
    y_test_pred = model.predict(X_test) * 100.0
    y_test_true = y_test * 100.0

    r2_train = r2_score(y_train_true, y_train_pred)
    r2_test = r2_score(y_test_true, y_test_pred)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 9))
    plot_pred_vs_true(
        y_train_pred, y_train_true, ax=ax1,
        title='(B) Predicted VIX vs true VIX on train set',
        r2_text=f'Train $r^2 = {r2_train:.3f}$',
    )
    plot_pred_vs_true(
        y_test_pred, y_test_true, ax=ax2,
        title='(C) Predicted VIX vs true VIX on test set',
        r2_text=f'Test $r^2 = {r2_test:.3f}$',
    )

    for ax in (ax1, ax2):
        ax.set_xlim([5, 88])
        ax.set_ylim([5, 92])

    plt.subplots_adjust(wspace=0.25, bottom=0.15)
    fig.savefig('vix_pred_vs_true_2019_2022.png', dpi=300, bbox_inches='tight')
    plt.show()
