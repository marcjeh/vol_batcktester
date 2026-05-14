import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline


class VolSmile:
    '''Smile de volatilité pour un tenor fixe. Cubic spline en strike, extrapolation linéaire.'''

    def __init__(self, t_years, strikes, vols):
        self.t_years = t_years
        # Déduplique les strikes (moyenne des vols)
        u_k, inv = np.unique(strikes.astype(float), return_inverse=True)
        u_v = np.array([vols.astype(float)[inv == i].mean() for i in range(len(u_k))])
        self._k, self._v = u_k, u_v
        self._spline = CubicSpline(self._k, self._v, extrapolate=False) if len(self._k) >= 4 else None

    def vol(self, strike):
        '''Vol interpolée/extrapolée au strike donné.'''
        k = float(strike)
        if k < self._k[0]:  # extrapolation gauche linéaire
            slope = (self._v[1] - self._v[0]) / (self._k[1] - self._k[0]) if len(self._k) >= 2 else 0
            return self._v[0] + slope * (k - self._k[0])
        if k > self._k[-1]:  # extrapolation droite linéaire
            slope = (self._v[-1] - self._v[-2]) / (self._k[-1] - self._k[-2]) if len(self._k) >= 2 else 0
            return self._v[-1] + slope * (k - self._k[-1])
        if self._spline:
            return float(self._spline(k))
        return float(np.interp(k, self._k, self._v))


class VolSurface:
    '''Surface de vol complète pour une date. Interpolation linéaire entre tenors.'''

    def __init__(self, date, df):
        self.date = date
        self._smiles = {}
        df = df[df['T_YEARS'] > 0].dropna(subset=['T_YEARS', 'STRIKE', 'VOL'])
        for t, grp in df.groupby('T_YEARS'):
            self._smiles[round(float(t), 6)] = VolSmile(float(t), grp['STRIKE'].values, grp['VOL'].values)
        self._tenors = np.array(sorted(self._smiles))

    def vol(self, strike, t_years):
        '''Vol interpolée pour un strike et une maturité (années).'''
        if len(self._tenors) == 1:
            return self._smiles[self._tenors[0]].vol(strike)
        idx = np.searchsorted(self._tenors, t_years)
        # Extrapolation
        if idx == 0:
            t0, t1 = self._tenors[0], self._tenors[1]
        elif idx >= len(self._tenors):
            t0, t1 = self._tenors[-2], self._tenors[-1]
        else:
            t0, t1 = self._tenors[idx - 1], self._tenors[idx]
        v0 = self._smiles[t0].vol(strike)
        v1 = self._smiles[t1].vol(strike)
        w = (t_years - t0) / (t1 - t0) if t1 != t0 else 0
        return v0 + w * (v1 - v0)


class VolSurfaceFactory:
    '''Fabrique des VolSurface par date à la demande (avec cache).'''

    def __init__(self, vol_df):
        self._df = vol_df.copy()
        self._df['DATE'] = pd.to_datetime(self._df['DATE'])
        self._cache = {}

    def get(self, date):
        '''Retourne la surface de vol pour la date donnée.'''
        date = pd.Timestamp(date).normalize()
        if date not in self._cache:
            sub = self._df[self._df['DATE'] == date]
            if sub.empty:
                sub = self._df[self._df['DATE'] <= date]
                sub = self._df[self._df['DATE'] == sub['DATE'].max()]
            self._cache[date] = VolSurface(date, sub)
        return self._cache[date]
