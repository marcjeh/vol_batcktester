from dataclasses import dataclass
from typing import Optional
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ContractSpecification:
    '''
    Spécification d'une jambe d'option.
    strike_type : "ATM" | "FIXED" | "DELTA"
    '''
    option_type:  str             # "C" ou "P"
    tenor:        str             # ex: "1M", "3M"
    strike_type:  str  = 'ATM'
    strike_value: Optional[float] = None   # si FIXED
    delta_target: Optional[float] = None   # si DELTA (ex: 0.25)
    notional:     float = 1.0              # +1 long, -1 short
    leg_label:    str   = ''

    def resolve_strike(self, forward, pricing_engine=None,
                       valuation_date=None, expiry_date=None):
        '''Calcule le strike numérique selon le strike_type.'''
        if self.strike_type == 'FIXED':
            return self.strike_value
        if self.strike_type == 'ATM':
            return forward
        if self.strike_type == 'DELTA':
            return _solve_delta_strike(self.delta_target, self.option_type,
                                       forward, pricing_engine,
                                       valuation_date, expiry_date)
        raise ValueError(f"strike_type inconnu : {self.strike_type}")


def _solve_delta_strike(delta_target, option_type, forward,
                        engine, val_date, exp_date, tol=1e-6, max_iter=100):
    '''Bissection pour trouver le strike tel que |delta| = delta_target.'''
    val = pd.Timestamp(val_date).normalize()
    exp = pd.Timestamp(exp_date).normalize()
    T   = max((exp - val).days / 365.0, 1e-6)
    S   = engine.fwd_cf.get(val).spot
    rd  = engine.rd_fact.get(val).rate(T)
    rf  = engine.rf_fact.get(val).rate(T)
    vol_sf = engine.vol_sf.get(val)

    from pricing.pricing_engine import garman_kohlhagen
    target = abs(delta_target)

    def delta_at(K):
        sigma = vol_sf.vol(K, T)
        return abs(garman_kohlhagen(S, K, T, sigma, rd, rf, option_type).delta)

    K_lo, K_hi = forward * 0.5, forward * 1.5
    for _ in range(max_iter):
        K_mid = (K_lo + K_hi) / 2
        if abs(delta_at(K_mid) - target) < tol:
            return K_mid
        if option_type == 'C':
            K_lo, K_hi = (K_mid, K_hi) if delta_at(K_mid) > target else (K_lo, K_mid)
        else:
            K_lo, K_hi = (K_lo, K_mid) if delta_at(K_mid) > target else (K_mid, K_hi)
    return (K_lo + K_hi) / 2
