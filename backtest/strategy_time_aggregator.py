from typing import List, Dict, Optional
import pandas as pd
import numpy as np
from strategy.strategy_designer import StrategyDesigner, LivePosition
from backtest.cash_management import CashManagement


class StrategyTimeAggregator:
    '''Boucle principale du backtest. Dispatche chaque jour vers @StandardDate ou @RollDate.'''

    def __init__(self, strategies, business_dates, pricing_engine,
                 spot_df, hedge_cost_bps=0.5, initial_cash=0.0, signals=None):
        '''
        strategies     : liste de StrategyDesigner
        business_dates : DatetimeIndex des jours de simulation
        pricing_engine : PricingEngine partagé
        spot_df        : DataFrame avec colonnes DATE, SPOT
        signals        : dict {strategy_name: VolRegimeSignal} (optionnel)
        '''
        self.strategies = strategies
        self.dates      = pd.DatetimeIndex(sorted(business_dates))
        self.engine     = pricing_engine
        self.spot_s     = spot_df.set_index(pd.to_datetime(spot_df['DATE']))['SPOT'].astype(float)
        self.signals    = signals or {}
        self._pos:  Dict[str, Optional[LivePosition]]  = {s.name: None for s in strategies}
        self._cash: Dict[str, CashManagement] = {
            s.name: CashManagement(s.name, initial_cash, hedge_cost_bps) for s in strategies
        }

    def run(self, verbose=True):
        '''Exécute le backtest. Retourne {strategy_name: DataFrame P&L}.'''
        n = len(self.dates)
        for i, date in enumerate(self.dates):
            if verbose and i % 50 == 0:
                print(f"  [{i+1:4d}/{n}] {date.date()}", end='\r')
            spot = float(self.spot_s.asof(date))
            for strat in self.strategies:
                if strat.roll_scheduler.is_roll_date(date):
                    self._on_roll(strat, date, spot)
                else:
                    self._on_standard(strat, date, spot)
        if verbose:
            print(f"\nBacktest terminé.")
        return {name: cm.to_dataframe() for name, cm in self._cash.items()}

    def _on_roll(self, strat, date, spot):
        '''@RollDate : ferme la position existante, ouvre la nouvelle (si signal actif).'''
        name = strat.name
        cm   = self._cash[name]
        # Fermeture
        if self._pos[name] is not None:
            cm.record_close(date, self._close_value(self._pos[name], date, spot))
            self._pos[name] = None
        # Vérification signal
        sig = self.signals.get(name)
        if sig and not sig.is_active(date):
            return
        # Ouverture
        spot_hist  = self.spot_s[self.spot_s.index <= date].tail(63)
        pos        = strat.open_position(date, spot_series=spot_hist)
        self._pos[name] = pos
        cm.record_open(date, -pos.total_premium)  # prime payée = cash sortant
        self._rebalance(pos, date, spot)

    def _on_standard(self, strat, date, spot):
        '''@StandardDate : MTM des options + rééquilibrage delta hedge.'''
        name = strat.name
        cm   = self._cash[name]
        pos  = self._pos[name]
        if pos is None:
            return

        prev_value = sum(l.current_price for l in pos.legs)
        greeks = {'delta': 0.0, 'gamma': 0.0, 'vega': 0.0, 'theta': 0.0}

        for leg in pos.legs:
            sign = 1.0 if leg.notional > 0 else -1.0
            if leg.expiry_date <= date:
                # Option expirée → valeur intrinsèque
                leg.current_price = max(spot - leg.strike, 0) if leg.contract.option_type == 'C' \
                                    else max(leg.strike - spot, 0)
                leg.current_price *= abs(leg.notional)
                leg.delta_units = 0.0
                continue

            res = self.engine.price(date, leg.contract.option_type,
                                    leg.strike, leg.expiry_date, abs(leg.notional))
            # Attribution Greeks (approximation premier ordre)
            prev = self.engine.price(
                date - pd.Timedelta(days=1),
                leg.contract.option_type, leg.strike, leg.expiry_date, abs(leg.notional)
            )
            dS = spot - prev.S
            dV = res.sigma - prev.sigma
            greeks['delta'] += sign * prev.delta * dS
            greeks['gamma'] += sign * 0.5 * prev.gamma * dS**2
            greeks['vega']  += sign * prev.vega  * (dV * 100)
            greeks['theta'] += sign * prev.theta

            leg.current_price = res.price
            leg.delta_units   = res.delta * sign

        option_pnl = sum(l.current_price for l in pos.legs) - prev_value
        new_hedge  = self._rebalance(pos, date, spot)
        cm.update_daily(date, option_pnl, new_hedge, spot, greeks)

    def _close_value(self, pos, date, spot):
        '''Calcule la valeur de fermeture d'une position (reçu si long).'''
        total = 0.0
        for leg in pos.legs:
            sign = 1.0 if leg.notional > 0 else -1.0
            if leg.expiry_date <= date:
                p = max(spot - leg.strike, 0) if leg.contract.option_type == 'C' \
                    else max(leg.strike - spot, 0)
            else:
                p = self.engine.price(date, leg.contract.option_type,
                                      leg.strike, leg.expiry_date, 1.0).price
            total += sign * p * abs(leg.notional)
        return total

    def _rebalance(self, pos, date, spot):
        '''Rééquilibre le hedge delta-neutre. Retourne le nouveau hedge total.'''
        target = -sum(l.delta_units for l in pos.legs)
        pos.hedge_units = target
        return target

    def performance_summary(self):
        '''Tableau récapitulatif des métriques par stratégie.'''
        rows = []
        for name, cm in self._cash.items():
            row = {'strategy': name}
            row.update(cm.summary())
            rows.append(row)
        return pd.DataFrame(rows).set_index('strategy')
