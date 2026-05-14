import pandas as pd
import numpy as np


class VolRegimeSignal:
    '''
    Signal de régime basé sur le z-score de la vol ATM.
    HIGH_VOL → short vol | LOW_VOL → long vol | NEUTRAL → flat
    '''

    def __init__(self, atm_vol_series, lookback=63, threshold=0.75,
                 signal_mode='SHORT_VOL', min_hold_days=5):
        '''
        atm_vol_series : pd.Series indexée par date, valeurs en décimal
        lookback       : fenêtre glissante pour le z-score (jours)
        threshold      : seuil de classification HIGH/LOW
        signal_mode    : "SHORT_VOL" | "LONG_VOL" | "ALWAYS"
        min_hold_days  : durée minimale de maintien d'une position active
        '''
        self.lookback      = lookback
        self.threshold     = threshold
        self.signal_mode   = signal_mode
        self.min_hold_days = min_hold_days
        self._df = self._build(atm_vol_series.sort_index().dropna())

    def _build(self, s):
        ma  = s.rolling(self.lookback, min_periods=self.lookback // 4).mean()
        std = s.rolling(self.lookback, min_periods=self.lookback // 4).std()
        z   = (s - ma) / std.replace(0, np.nan)

        regime = pd.Series('NEUTRAL', index=s.index)
        regime[z >  self.threshold] = 'HIGH_VOL'
        regime[z < -self.threshold] = 'LOW_VOL'

        if self.signal_mode == 'ALWAYS':
            active = pd.Series(True, index=s.index)
        else:
            trigger = regime == ('HIGH_VOL' if self.signal_mode == 'SHORT_VOL' else 'LOW_VOL')
            active  = trigger.copy()
            hold    = 0
            for i in range(len(active)):
                if trigger.iloc[i]:
                    hold = self.min_hold_days
                if hold > 0:
                    active.iloc[i] = True
                    hold -= 1

        return pd.DataFrame({'atm_vol': s, 'vol_ma': ma, 'vol_zscore': z,
                              'regime': regime, 'active': active})

    def is_active(self, date):
        '''True si la stratégie doit être active à cette date.'''
        date = pd.Timestamp(date).normalize()
        row  = self._df.asof(date) if date not in self._df.index else self._df.loc[date]
        return bool(row['active']) if row is not None else True

    def entry_dates(self):
        '''Dates de passage de inactif → actif.'''
        diff = self._df['active'].astype(int).diff().fillna(0)
        return self._df.index[diff == 1]

    def exit_dates(self):
        '''Dates de passage de actif → inactif.'''
        diff = self._df['active'].astype(int).diff().fillna(0)
        return self._df.index[diff == -1]

    def to_dataframe(self):
        return self._df.copy()


def build_signal_from_bundle(bundle, tenor='1M', lookback=63, threshold=0.75,
                              signal_mode='SHORT_VOL', min_hold_days=5):
    '''Construit un VolRegimeSignal depuis un MarketDataBundle.'''
    vs = bundle.vol_surface.copy()
    vs['DATE'] = pd.to_datetime(vs['DATE'])
    atm = vs[(vs['TYPE'] == 'ATM') & (vs['Tenor'] == tenor)].groupby('DATE')['VOL'].mean().sort_index()
    if atm.empty:
        raise ValueError(f"Pas de données ATM pour le tenor {tenor}")
    return VolRegimeSignal(atm, lookback, threshold, signal_mode, min_hold_days)
