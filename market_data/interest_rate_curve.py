import numpy as np
import pandas as pd


class InterestRateCurve:
    '''Courbe de taux pour une devise et une date. Interpolation/extrapolation linéaire.'''

    def __init__(self, date, df, currency=''):
        self.date = date
        self.currency = currency
        df = df.dropna(subset=['T_YEARS', 'RATE']).sort_values('T_YEARS')
        self._t = df['T_YEARS'].values.astype(float)
        self._r = df['RATE'].values.astype(float)

    def rate(self, t):
        '''Taux interpolé/extrapolé en t (années).'''
        return float(np.interp(t, self._t, self._r))

    def discount_factor(self, t):
        '''Facteur d'actualisation exp(-r*t).'''
        return np.exp(-self.rate(t) * t)


class InterestRateCurveFactory:
    '''Fabrique des InterestRateCurve par date à la demande (avec cache).'''

    def __init__(self, rate_df, currency=''):
        self._df = rate_df.copy()
        self._df['DATE'] = pd.to_datetime(self._df['DATE'])
        self.currency = currency
        self._cache = {}

    def get(self, date):
        '''Retourne la courbe de taux pour la date donnée.'''
        date = pd.Timestamp(date).normalize()
        if date not in self._cache:
            sub = self._df[self._df['DATE'] == date]
            if sub.empty:  # fallback date précédente
                sub = self._df[self._df['DATE'] <= date]
                sub = self._df[self._df['DATE'] == sub['DATE'].max()]
            self._cache[date] = InterestRateCurve(date, sub, self.currency)
        return self._cache[date]
