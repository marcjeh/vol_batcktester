import pandas as pd
import numpy as np
from pathlib import Path


def load_spot(path):
    '''Charge le spot. Retourne DATE, SPOT.'''
    df = pd.read_parquet(path)
    df['DATE'] = pd.to_datetime(df['DATE'])
    df['MID_PRICE'] = pd.to_numeric(df['MID_PRICE'], errors='coerce')
    return df[['DATE', 'MID_PRICE']].rename(columns={'MID_PRICE': 'SPOT'}).dropna().sort_values('DATE').reset_index(drop=True)


def load_forward_curve(path):
    '''Charge les points forward. Retourne DATE, Tenor, MATURITY, FWD_POINTS, DAYS_MAT.'''
    df = pd.read_parquet(path)
    df['DATE'] = pd.to_datetime(df['DATE'])
    df['MATURITY'] = pd.to_datetime(df['Maturity'])
    df = df.rename(columns={'MID_PRICE': 'FWD_POINTS'})
    df['FWD_POINTS'] = pd.to_numeric(df['FWD_POINTS'], errors='coerce')
    df['DAYS_MAT'] = pd.to_numeric(df['DAYS_MAT'], errors='coerce')
    return df[['DATE', 'Tenor', 'MATURITY', 'FWD_POINTS', 'DAYS_MAT']].dropna(subset=['FWD_POINTS']).sort_values(['DATE', 'DAYS_MAT']).reset_index(drop=True)


def load_rate_curve(path, currency=''):
    '''Charge une courbe de taux (%). Convertit en décimal. Retourne DATE, Tenor, MATURITY, RATE, T_YEARS.'''
    df = pd.read_parquet(path)
    df['DATE'] = pd.to_datetime(df['DATE'])
    df['MATURITY'] = pd.to_datetime(df['Maturity'])
    df['RATE'] = pd.to_numeric(df['MID_PRICE'], errors='coerce') / 100.0
    df['T_YEARS'] = (df['MATURITY'] - df['DATE']).dt.days / 365.0
    if currency:
        df['CCY'] = currency
    return df[['DATE', 'Tenor', 'MATURITY', 'RATE', 'T_YEARS']].dropna().sort_values(['DATE', 'T_YEARS']).reset_index(drop=True)


def load_vol_surface(path):
    '''Charge la surface de vol (%). Convertit en décimal. Retourne DATE, Tenor, MATURITY, T_YEARS, DELTA, TYPE, STRIKE, VOL.'''
    df = pd.read_parquet(path)
    df['DATE'] = pd.to_datetime(df['DATE'])
    df['MATURITY'] = pd.to_datetime(df['MATURITY'])
    df = df.rename(columns={'MID_PRICE': 'VOL', 'MID_STRIKE': 'STRIKE', 'Delta': 'DELTA', 'Type': 'TYPE'})
    df['VOL'] = pd.to_numeric(df['VOL'], errors='coerce') / 100.0
    df['STRIKE'] = pd.to_numeric(df['STRIKE'], errors='coerce')
    df['T_YEARS'] = (df['MATURITY'] - df['DATE']).dt.days / 365.0
    return df[['DATE', 'Tenor', 'MATURITY', 'T_YEARS', 'DELTA', 'TYPE', 'STRIKE', 'VOL']].dropna(subset=['VOL', 'STRIKE']).sort_values(['DATE', 'T_YEARS', 'STRIKE']).reset_index(drop=True)


class MarketDataBundle:
    '''Charge et regroupe toutes les données de marché pour une paire FX.'''

    def __init__(self, data_dir, pair='eurusd', foreign_ccy='EUR', domestic_ccy='USD'):
        p = Path(data_dir)
        self.pair = pair.lower()
        print(f"Loading {pair.upper()}...")
        self.spot         = load_spot(p / f"{self.pair}_spot.parquet")
        self.forward      = load_forward_curve(p / f"{self.pair}_forwardcurve.parquet")
        self.rate_foreign = load_rate_curve(p / f"{self.pair}_depocurve1.parquet", foreign_ccy)
        self.rate_domestic= load_rate_curve(p / f"{self.pair}_depocurve2.parquet", domestic_ccy)
        self.vol_surface  = load_vol_surface(p / f"{self.pair}_volatilitysurface.parquet")
        print(f"  Spot: {len(self.spot):,} | Fwd: {len(self.forward):,} | Vol: {len(self.vol_surface):,} rows")

    @property
    def common_dates(self):
        '''Dates communes à tous les datasets.'''
        dates = (set(self.spot['DATE']) & set(self.forward['DATE']) &
                 set(self.rate_foreign['DATE']) & set(self.rate_domestic['DATE']) &
                 set(self.vol_surface['DATE']))
        return pd.DatetimeIndex(sorted(dates))
