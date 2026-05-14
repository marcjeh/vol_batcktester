import numpy as np
import pandas as pd
from scipy.stats import norm
from dataclasses import dataclass


@dataclass
class PricingResult:
    '''Résultat de pricing : prix + Greeks.'''
    option_type: str
    price: float
    delta: float
    gamma: float
    vega: float   # par point de vol (divisé par 100)
    theta: float  # par jour calendaire
    sigma: float
    S: float
    K: float
    T: float
    rd: float
    rf: float


def garman_kohlhagen(S, K, T, sigma, rd, rf, option_type='C'):
    '''
    Prix et Greeks d'une option FX européenne (modèle Garman-Kohlhagen).
    S  : spot, K : strike, T : maturité (années)
    rd : taux domestique, rf : taux étranger (décimaux)
    option_type : "C" call, "P" put
    '''
    if T <= 0:
        intrinsic = max(S - K, 0) if option_type == 'C' else max(K - S, 0)
        delta_val = (1.0 if S > K else 0.0) if option_type == 'C' else (-1.0 if S < K else 0.0)
        return PricingResult(option_type, intrinsic, delta_val, 0, 0, 0, sigma, S, K, T, rd, rf)

    sqrt_T = np.sqrt(T)
    d1 = (np.log(S / K) + (rd - rf + 0.5 * sigma**2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T

    e_rf = np.exp(-rf * T)
    e_rd = np.exp(-rd * T)
    n_d1 = norm.pdf(d1)

    if option_type == 'C':
        price = S * e_rf * norm.cdf(d1) - K * e_rd * norm.cdf(d2)
        delta = e_rf * norm.cdf(d1)
        theta = (-(S * sigma * e_rf * n_d1) / (2 * sqrt_T)
                 - rd * K * e_rd * norm.cdf(d2)
                 + rf * S * e_rf * norm.cdf(d1)) / 365.0
    else:
        price = K * e_rd * norm.cdf(-d2) - S * e_rf * norm.cdf(-d1)
        delta = -e_rf * norm.cdf(-d1)
        theta = (-(S * sigma * e_rf * n_d1) / (2 * sqrt_T)
                 + rd * K * e_rd * norm.cdf(-d2)
                 - rf * S * e_rf * norm.cdf(-d1)) / 365.0

    gamma = e_rf * n_d1 / (S * sigma * sqrt_T)
    vega  = S * e_rf * n_d1 * sqrt_T / 100.0

    return PricingResult(option_type, price, delta, gamma, vega, theta, sigma, S, K, T, rd, rf)


class PricingEngine:
    '''Moteur de pricing : récupère les données de marché et appelle Garman-Kohlhagen.'''

    def __init__(self, vol_surface_factory, forward_curve_factory,
                 rate_foreign_factory, rate_domestic_factory):
        self.vol_sf  = vol_surface_factory
        self.fwd_cf  = forward_curve_factory
        self.rf_fact = rate_foreign_factory
        self.rd_fact = rate_domestic_factory

    def price(self, valuation_date, option_type, strike, expiry_date, notional=1.0):
        '''Price une option et retourne un PricingResult scalé au notionnel.'''
        val  = pd.Timestamp(valuation_date).normalize()
        exp  = pd.Timestamp(expiry_date).normalize()
        T    = max((exp - val).days / 365.0, 0.0)
        S    = self.fwd_cf.get(val).spot
        sigma= self.vol_sf.get(val).vol(strike, T)
        rd   = self.rd_fact.get(val).rate(T)
        rf   = self.rf_fact.get(val).rate(T)
        res  = garman_kohlhagen(S, strike, T, sigma, rd, rf, option_type)
        if notional != 1.0:
            res = PricingResult(res.option_type, res.price * notional,
                                res.delta * notional, res.gamma * notional,
                                res.vega * notional, res.theta * notional,
                                res.sigma, res.S, res.K, res.T, res.rd, res.rf)
        return res

    def forward(self, date, t_years):
        '''Forward interpolé à t_years depuis date.'''
        return self.fwd_cf.get(date).forward(t_years)

    def spot(self, date):
        '''Spot à la date donnée.'''
        return self.fwd_cf.get(date).spot
