import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import yfinance as yf
from mpl_toolkits.axes_grid1 import make_axes_locatable
from sklearn.linear_model import LinearRegression

from Mixmethods import TRVarProVolEstimator

lowess = sm.nonparametric.lowess

FONTSIZE = 15
BIG_FONTSIZE = 20
XBIG_FONTSIZE = 25
XXBIG_FONTSIZE = 30

plt.rcParams.update({
    'figure.figsize': (12, 8),
    'lines.linewidth': 1,
    'lines.markersize': 3,
    'legend.fontsize': BIG_FONTSIZE,
    'axes.grid': True,
    'grid.alpha': 0.4,
    'xtick.labelsize': BIG_FONTSIZE,
    'ytick.labelsize': BIG_FONTSIZE,
    'legend.framealpha': 0.5,
    'figure.dpi': 120,
    'hist.bins': 20,
    'axes.labelsize': XBIG_FONTSIZE,
    'axes.titlesize': XXBIG_FONTSIZE,
})


def make_cmap(hex_list):
    rgb = [
        [int(h.strip('#')[i:i + 2], 16) / 256.0 for i in (0, 2, 4)]
        for h in hex_list
    ]
    stops = list(np.linspace(0, 1, len(rgb)))
    cdict = {
        col: [[stops[i], rgb[i][c], rgb[i][c]] for i in range(len(stops))]
        for c, col in enumerate(('red', 'green', 'blue'))
    }
    return mpl.colors.LinearSegmentedColormap('custom_cmap', segmentdata=cdict, N=256)


CMAP = make_cmap(['7678ed', '70e000', 'e01e37'])


def plot_vol_against_feature(feature, target, ax, feature_name=None, target_name='Volatility',
                             color_var=None, cmap='YlOrRd', lowess_frac=0.25,
                             add_kernel_plot=True, add_vertical_lowess=False, cbar_label=None):
    if color_var is not None:
        sc = ax.scatter(feature, target, c=color_var, cmap=cmap, alpha=0.5, s=20)
        cbar = plt.colorbar(sc, ax=ax)
        cbar.ax.tick_params(labelsize=FONTSIZE)
        if cbar_label:
            cbar.set_label(cbar_label, fontsize=XBIG_FONTSIZE)
    else:
        ax.scatter(feature, target, color='r', alpha=0.5, s=20)

    if add_kernel_plot:
        x, y = lowess(target, feature, frac=lowess_frac, return_sorted=True).T
        ax.plot(x, y, linewidth=1.5, color='C0')
    if add_vertical_lowess:
        x, y = lowess(feature, target, frac=lowess_frac, return_sorted=True).T
        ax.plot(y, x, linewidth=1.5, color='k', linestyle='--')

    ax.set_ylabel(target_name, fontsize=XBIG_FONTSIZE)
    ax.set_xlabel(feature_name, fontsize=XBIG_FONTSIZE)


def plot_3d_plane(X, Y, Z, ax, n_grid=20, view=(10, 35), labelpad=25,
                  xlabel=None, ylabel=None, zlabel=None, coeffs=None):
    xg, yg = np.meshgrid(np.linspace(min(X), max(X), n_grid), np.linspace(min(Y), max(Y), n_grid))
    xf, yf_ = xg.reshape(-1), yg.reshape(-1)

    if coeffs is None:
        reg = LinearRegression().fit(np.stack([X, Y]).T, Z)
        coeffs = {'beta_0': reg.intercept_, 'beta_1': reg.coef_[0], 'beta_2': reg.coef_[1]}

    z_plane = coeffs['beta_0'] + coeffs['beta_1'] * xf + coeffs['beta_2'] * yf_
    z_pred = coeffs['beta_0'] + coeffs['beta_1'] * X + coeffs['beta_2'] * Y
    resid = Z - z_pred

    norm = mpl.colors.TwoSlopeNorm(vmin=resid.min(), vcenter=0, vmax=resid.max())
    sc = ax.scatter(X, Y, Z, marker='o', c=resid, s=10, cmap=CMAP, alpha=0.7, norm=norm)
    ax.plot_trisurf(xf, yf_, z_plane, alpha=0.4, color='grey')

    ax.set_xlabel(xlabel, fontsize=XBIG_FONTSIZE, labelpad=labelpad)
    ax.set_ylabel(ylabel, fontsize=XBIG_FONTSIZE, labelpad=labelpad)
    ax.set_zlabel(zlabel, fontsize=XBIG_FONTSIZE, labelpad=labelpad, rotation=90)
    ax.zaxis.set_rotate_label(False)

    cbar = plt.colorbar(sc, ax=ax, shrink=0.7, pad=0.1)
    cbar.ax.set_ylabel('True - Predicted VIX', fontsize=XBIG_FONTSIZE)
    ax.view_init(*view)
    try:
        ax.set_box_aspect(None, zoom=1.35)
    except TypeError:
        ax.dist = 8


def plot_ratio_residuals(y_pred, y_target, ax, color='r', add_lowess=True):
    residuals = y_target / y_pred
    ax.scatter(y_target, residuals, alpha=0.4, s=20, color=color)
    ax.axhline(1, linestyle='--', color='k', alpha=0.5)
    ax.set_ylabel('True / Predicted', fontsize=XBIG_FONTSIZE)
    ax.set_xlabel('True VIX', fontsize=XBIG_FONTSIZE)

    if add_lowess:
        x, y = lowess(residuals, y_target, frac=0.25, return_sorted=True).T
        ax.plot(x, y, linewidth=1.5, color='C0')

    divider = make_axes_locatable(ax)
    cax = divider.append_axes('right', size='15%', pad=0.05)
    cax.hist(residuals, bins=50, orientation='horizontal', color=color, alpha=0.6)
    cax.axhline(1, linestyle='--', color='k', alpha=0.5)
    cax.axis('off')


def plot_residual_timeseries(y, label, ax, secondary=None, secondary_label=None,
                             color='r', color_secondary='k'):
    ax.set_ylabel(label, fontsize=XBIG_FONTSIZE)
    y.plot(ax=ax, color=color, label=label, linewidth=1)
    ax.axhline(1, linestyle='--', color='C0', alpha=0.5)

    handles, _ = ax.get_legend_handles_labels()
    if secondary is not None:
        ax2 = ax.twinx()
        ax2.set_ylabel(secondary_label, color=color_secondary, fontsize=XBIG_FONTSIZE)
        ax2.tick_params(axis='y', colors=color_secondary)
        secondary.plot(ax=ax2, color=color_secondary, alpha=0.5, linewidth=1, label=secondary_label)
        ax2.grid(False)
        h2, _ = ax2.get_legend_handles_labels()
        handles.extend(h2)

    ax.legend(handles=handles, loc='upper left', fontsize=FONTSIZE, framealpha=0.4)
    ax.set_xlabel('')


if __name__ == '__main__':
    spx = yf.download('^GSPC', start='1996-01-01', end='2022-05-15', progress=False)['Close'].squeeze()
    vix = yf.download('^VIX', start='1996-01-01', end='2022-05-15', progress=False)['Close'].squeeze() / 100.0

    spx_returns = np.log(spx / spx.shift(1))
    lagged = pd.concat([spx_returns.shift(i) for i in range(1000)], axis=1)
    data = pd.concat([lagged, vix.rename('target')], axis=1).dropna()

    train = data.loc[:'2018-12-31']
    X_train, y_train = train.iloc[:, :-1].values, train['target'].values

    model = TRVarProVolEstimator(kernel_type='2exp')
    model.fit(X_train, y_train)

    D = np.empty((X_train.shape[0], 3))
    D[:, 0] = 1.0
    model._update_design_matrix(model.eta_, X_train, X_train ** 2, D)

    R1 = pd.Series(D[:, 1] * 100.0, index=train.index)
    Sigma = pd.Series(D[:, 2] * 100.0 * np.sqrt(252.0), index=train.index)
    vix_true = pd.Series(y_train * 100.0, index=train.index)
    vix_pred = pd.Series((D @ model.beta_) * 100.0, index=train.index)
    ratio_res = vix_true / vix_pred

    fig = plt.figure(figsize=(24, 28))
    gs = fig.add_gridspec(3, 2, hspace=0.45, wspace=0.25)

    axA = fig.add_subplot(gs[0, 0])
    plot_vol_against_feature(
        R1, vix_true, ax=axA, feature_name='$R_1$', target_name='VIX',
        color_var=Sigma, cmap=CMAP, cbar_label=r'$\Sigma$',
    )
    axA.set_title('(A) VIX vs $R_1$', fontsize=XXBIG_FONTSIZE, y=-0.25)

    axB = fig.add_subplot(gs[0, 1])
    plot_vol_against_feature(
        Sigma, vix_true, ax=axB, feature_name=r'$\Sigma$', target_name='VIX',
        color_var=R1, cmap=CMAP, cbar_label='$R_1$',
    )
    axB.plot([10, 70], [10, 70], 'k--', linewidth=1.5, alpha=0.5)
    axB.set_title(r'(B) VIX vs $\Sigma$', fontsize=XXBIG_FONTSIZE, y=-0.25)

    axC = fig.add_subplot(gs[1, 0])
    plot_vol_against_feature(
        R1, Sigma, ax=axC, feature_name='$R_1$', target_name=r'$\Sigma$',
        color_var=vix_true, cmap=CMAP, add_vertical_lowess=True, cbar_label='VIX',
    )
    axC.set_title(r'(C) $\Sigma$ vs $R_1$. Dashed black line: $E[R_1|\Sigma]$', fontsize=XXBIG_FONTSIZE, y=-0.25)

    axD = fig.add_subplot(gs[1, 1], projection='3d')
    plot_3d_plane(R1, Sigma, vix_true, ax=axD, xlabel='$R_1$', ylabel=r'$\Sigma$', zlabel='VIX')
    axD.set_title(r'(D) 3D scatter plot of VIX vs $R_1$ and $\Sigma$.', fontsize=XXBIG_FONTSIZE, y=-0.25)

    axE = fig.add_subplot(gs[2, 0])
    plot_ratio_residuals(vix_pred, vix_true, ax=axE, color='#e01e37')
    axE.set_title('(E) (Ratio) residuals vs VIX', fontsize=XXBIG_FONTSIZE, y=-0.25)

    axF = fig.add_subplot(gs[2, 1])
    plot_residual_timeseries(
        ratio_res, label='Residuals VIX', ax=axF, color='#e01e37',
        secondary=vix_true, secondary_label='VIX', color_secondary='k',
    )
    axF.set_title('(F) (Ratio) residuals time series', fontsize=XXBIG_FONTSIZE, y=-0.25)

    fig.savefig('my_6panel_plot0.png', format='png', bbox_inches='tight')
    plt.show()
