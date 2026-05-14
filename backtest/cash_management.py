from dataclasses import dataclass, field
from typing import List
import pandas as pd
import numpy as np


@dataclass
class DailyRecord:
    '''Enregistrement P&L journalier.'''
    date:              pd.Timestamp
    strategy_name:     str
    option_pnl:        float = 0.0
    hedge_pnl:         float = 0.0
    delta_pnl:         float = 0.0
    gamma_pnl:         float = 0.0
    vega_pnl:          float = 0.0
    theta_pnl:         float = 0.0
    premium_cashflow:  float = 0.0
    cumulative_pnl:    float = 0.0
    cash_balance:      float = 0.0


class CashManagement:
    '''Tient le livre de compte P&L et gère le delta hedge pour une stratégie.'''

    def __init__(self, strategy_name, initial_cash=0.0, hedge_cost_bps=0.5):
        self.strategy_name  = strategy_name
        self.cash           = initial_cash
        self.hedge_cost_bps = hedge_cost_bps / 10_000.0
        self._records: List[DailyRecord] = []
        self._cum_pnl = 0.0
        self._hedge_pos = 0.0  # unités de devise étrangère détenues

    def record_open(self, date, premium):
        '''Enregistre le cash flow à l'ouverture (premium > 0 = reçu).'''
        self.cash += premium
        self._cum_pnl += premium
        self._records.append(DailyRecord(date, self.strategy_name,
                                         premium_cashflow=premium,
                                         cumulative_pnl=self._cum_pnl,
                                         cash_balance=self.cash))

    def record_close(self, date, premium):
        '''Enregistre le cash flow à la fermeture.'''
        self.cash += premium
        self._cum_pnl += premium
        self._records.append(DailyRecord(date, self.strategy_name,
                                         premium_cashflow=premium,
                                         cumulative_pnl=self._cum_pnl,
                                         cash_balance=self.cash))

    def update_daily(self, date, option_pnl, new_hedge_units, spot, greeks_pnl=None):
        '''Met à jour le P&L en fin de journée et rééquilibre le delta hedge.'''
        delta_trade = new_hedge_units - self._hedge_pos
        cost        = abs(delta_trade) * spot * self.hedge_cost_bps
        hedge_pnl   = delta_trade * spot - cost
        self._hedge_pos = new_hedge_units

        self.cash     += option_pnl + hedge_pnl
        self._cum_pnl += option_pnl + hedge_pnl

        g = greeks_pnl or {}
        self._records.append(DailyRecord(
            date, self.strategy_name,
            option_pnl=option_pnl, hedge_pnl=hedge_pnl,
            delta_pnl=g.get('delta', 0), gamma_pnl=g.get('gamma', 0),
            vega_pnl=g.get('vega', 0),   theta_pnl=g.get('theta', 0),
            cumulative_pnl=self._cum_pnl, cash_balance=self.cash,
        ))

    def to_dataframe(self):
        '''Retourne le livre de compte comme DataFrame.'''
        if not self._records:
            return pd.DataFrame()
        return pd.DataFrame(vars(r) for r in self._records).set_index('date').sort_index()

    def summary(self):
        '''Métriques de performance résumées.'''
        df  = self.to_dataframe()
        if df.empty:
            return {}
        pnl = (df['option_pnl'] + df['hedge_pnl'] + df['premium_cashflow'])
        std = pnl.std()
        ds  = pnl[pnl < 0].std() * np.sqrt(252)
        cum = pnl.cumsum()
        mdd = float((cum - cum.cummax()).min())
        return {
            'total_pnl':    float(cum.iloc[-1]),
            'sharpe':       float(pnl.mean() / std * np.sqrt(252)) if std > 0 else np.nan,
            'sortino':      float(pnl.mean() * 252 / ds)           if ds  > 0 else np.nan,
            'max_drawdown': mdd,
            'win_rate':     float((pnl > 0).mean()),
            'n_days':       len(df),
        }
