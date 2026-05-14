import numpy as np


class SizingDesigner:
    '''Calcule le notionnel d'une position selon le mode choisi.'''

    def __init__(self, mode='FIXED_NOTIONAL', base_notional=1_000_000,
                 target_premium=None, vol_target=0.10, vol_lookback=21,
                 max_notional=None):
        '''
        mode : "FIXED_NOTIONAL" | "FIXED_PREMIUM" | "VOLATILITY_TARGET"
        base_notional : notionnel de référence
        target_premium : prime cible en devise domestique (FIXED_PREMIUM)
        vol_target : cible de vol annualisée (VOLATILITY_TARGET)
        '''
        self.mode          = mode
        self.base_notional = base_notional
        self.target_premium= target_premium
        self.vol_target    = vol_target
        self.vol_lookback  = vol_lookback
        self.max_notional  = max_notional

    def compute(self, option_price_per_unit=None, spot_series=None):
        '''Retourne le notionnel calculé selon le mode.'''
        if self.mode == 'FIXED_NOTIONAL':
            n = self.base_notional

        elif self.mode == 'FIXED_PREMIUM':
            if not option_price_per_unit:
                raise ValueError("option_price_per_unit requis pour FIXED_PREMIUM")
            n = self.target_premium / option_price_per_unit

        elif self.mode == 'VOLATILITY_TARGET':
            if spot_series is None or len(spot_series) < 2:
                n = self.base_notional
            else:
                rets = np.log(spot_series / spot_series.shift(1)).dropna()
                rv = float(rets.iloc[-self.vol_lookback:].std() * np.sqrt(252))
                n = self.base_notional * self.vol_target / rv if rv > 0 else self.base_notional
        else:
            raise ValueError(f"Mode inconnu : {self.mode}")

        if self.max_notional:
            n = min(n, self.max_notional)
        return float(n)
