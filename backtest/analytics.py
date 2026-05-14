import numpy as np
import pandas as pd


def sharpe_ratio(pnl, periods=252):
    '''Sharpe annualisé (rf = 0).'''
    s = pnl.std()
    return float(pnl.mean() / s * np.sqrt(periods)) if s > 0 else np.nan

def sortino_ratio(pnl, periods=252):
    '''Sortino annualisé (MAR = 0).'''
    ds = pnl[pnl < 0].std()
    return float(pnl.mean() / ds * np.sqrt(periods)) if ds > 0 else np.nan

def max_drawdown(cum_pnl):
    '''Drawdown maximum (absolu).'''
    return float((cum_pnl - cum_pnl.cummax()).min())

def calmar_ratio(pnl, periods=252):
    '''Retour annualisé / |max drawdown|.'''
    ann = pnl.mean() * periods
    mdd = abs(max_drawdown(pnl.cumsum()))
    return float(ann / mdd) if mdd > 0 else np.nan

def var_historical(pnl, confidence=0.95):
    '''VaR historique (retournée positive = perte).'''
    return float(-np.percentile(pnl.dropna(), (1 - confidence) * 100))

def cvar_historical(pnl, confidence=0.95):
    '''CVaR historique (Expected Shortfall).'''
    threshold = -var_historical(pnl, confidence)
    tail = pnl[pnl <= threshold]
    return float(-tail.mean()) if len(tail) > 0 else np.nan

def omega_ratio(pnl, threshold=0.0):
    '''Omega ratio : gains pondérés / pertes pondérées.'''
    gains  = (pnl[pnl > threshold] - threshold).sum()
    losses = (threshold - pnl[pnl <= threshold]).sum()
    return float(gains / losses) if losses > 0 else np.inf

def full_metrics(pnl, name=''):
    '''Retourne toutes les métriques dans une pd.Series.'''
    cum = pnl.cumsum()
    return pd.Series({
        'strategy':    name,
        'total_pnl':   float(cum.iloc[-1]),
        'ann_pnl':     float(pnl.mean() * 252),
        'ann_vol':     float(pnl.std() * np.sqrt(252)),
        'sharpe':      sharpe_ratio(pnl),
        'sortino':     sortino_ratio(pnl),
        'calmar':      calmar_ratio(pnl),
        'max_dd':      max_drawdown(cum),
        'var_95':      var_historical(pnl, .95),
        'cvar_95':     cvar_historical(pnl, .95),
        'omega':       omega_ratio(pnl),
        'win_rate':    float((pnl > 0).mean()),
        'skew':        float(pnl.skew()),
        'kurt':        float(pnl.kurt()),
        'n_days':      len(pnl),
    })
