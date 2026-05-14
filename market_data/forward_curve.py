import numpy as np
import pandas as pd

PIP_FACTOR = 1e-4  # EURUSD : 1 pip = 0.0001


class ForwardCurve:
    '''Courbe forward pour une date. Outright = spot + points * pip_factor.'''

    def __init__(self, date, spot, df, pip_factor=PIP_FACTOR):
        self.date = date
        self.spot = spot
        self.pip_factor = pip_factor
        df = df.dropna(subset=['FWD_POINTS']).copy()
        df['T_YEARS'] = df['DAYS_MAT'] / 365.0
        df = df.sort_values('T_YEARS')
        self._t   = df['T_YEARS'].values.astype(float)
        self._pts = df['FWD_POINTS'].values.astype(float)

    def forward(self, t):
        '''Forward outright interpolé en t (années).'''
        pts = float(np.interp(t, self._t, self._pts))
        return self.spot + pts * self.pip_factor

    def forward_from_date(self, maturity_date):
        '''Forward outright pour une date d'échéance absolue.'''
        t = (pd.Timestamp(maturity_date) - self.date).days / 365.0
        return self.forward(t)


class ForwardCurveFactory:
    '''Fabrique des ForwardCurve par date à la demande (avec cache).'''

    def __init__(self, forward_df, spot_df, pip_factor=PIP_FACTOR):
        self._fwd = forward_df.copy()
        self._fwd['DATE'] = pd.to_datetime(self._fwd['DATE'])
        self._spot = spot_df.set_index(pd.to_datetime(spot_df['DATE']))['SPOT']
        self.pip_factor = pip_factor
        self._cache = {}

    def get(self, date):
        '''Retourne la courbe forward pour la date donnée.'''
        date = pd.Timestamp(date).normalize()
        if date not in self._cache:
            sub = self._fwd[self._fwd['DATE'] == date]
            if sub.empty:
                sub = self._fwd[self._fwd['DATE'] <= date]
                sub = self._fwd[self._fwd['DATE'] == sub['DATE'].max()]
            spot = float(self._spot.asof(date))
            self._cache[date] = ForwardCurve(date, spot, sub, self.pip_factor)
        return self._cache[date]
