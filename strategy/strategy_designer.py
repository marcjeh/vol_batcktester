from dataclasses import dataclass, field
from typing import List, Optional
import pandas as pd
from strategy.contract_specification import ContractSpecification
from strategy.roll_scheduler import RollScheduler
from strategy.sizing_designer import SizingDesigner

# Correspondance tenor → jours
TENOR_DAYS = {
    'ON':1,'SN':2,'1W':7,'2W':14,'3W':21,
    '1M':30,'2M':61,'3M':91,'4M':122,'5M':152,'6M':182,
    '7M':213,'8M':243,'9M':274,'10M':304,'11M':335,
    '1Y':365,'18M':548,'2Y':730,'3Y':1095,'4Y':1460,'5Y':1825,
}


@dataclass
class LegPosition:
    '''Une jambe ouverte dans une position.'''
    contract:     ContractSpecification
    strike:       float
    expiry_date:  pd.Timestamp
    notional:     float
    open_price:   float
    open_date:    pd.Timestamp
    current_price:float = 0.0
    delta_units:  float = 0.0  # delta pondéré par le notionnel signé


@dataclass
class LivePosition:
    '''Position multi-jambes ouverte.'''
    strategy_name: str
    open_date:     pd.Timestamp
    legs:          List[LegPosition] = field(default_factory=list)
    hedge_units:   float = 0.0

    @property
    def total_premium(self):
        '''Prime nette payée à l'ouverture (positif = payé).'''
        return sum(l.notional * l.open_price for l in self.legs)


class StrategyDesigner:
    '''Assemble une stratégie multi-jambes et gère l'ouverture des positions.'''

    def __init__(self, name, legs, roll_scheduler, sizing_designer, pricing_engine=None):
        self.name           = name
        self.legs           = legs
        self.roll_scheduler = roll_scheduler
        self.sizing         = sizing_designer
        self.engine         = pricing_engine

    def open_position(self, roll_date, spot_series=None):
        '''Ouvre toutes les jambes à roll_date. Retourne un LivePosition.'''
        if self.engine is None:
            raise RuntimeError("pricing_engine non défini")
        live_legs = []
        for contract in self.legs:
            expiry   = roll_date + pd.Timedelta(days=TENOR_DAYS[contract.tenor.upper()])
            T        = max((expiry - roll_date).days / 365.0, 1e-6)
            fwd      = self.engine.forward(roll_date, T)
            strike   = contract.resolve_strike(fwd, self.engine, roll_date, expiry)
            # Prix unitaire pour le sizing
            unit     = self.engine.price(roll_date, contract.option_type, strike, expiry, 1.0)
            notional = self.sizing.compute(unit.price, spot_series) * contract.notional
            priced   = self.engine.price(roll_date, contract.option_type, strike, expiry, abs(notional))
            sign     = 1.0 if notional > 0 else -1.0
            live_legs.append(LegPosition(
                contract=contract, strike=strike, expiry_date=expiry,
                notional=notional, open_price=unit.price, open_date=roll_date,
                current_price=priced.price, delta_units=priced.delta * sign,
            ))
        return LivePosition(self.name, roll_date, live_legs)

    # -- Factories --

    @classmethod
    def short_straddle(cls, name, tenor, roll_scheduler, sizing, engine=None):
        '''Short ATM straddle : short call + short put.'''
        legs = [
            ContractSpecification('C', tenor, notional=-1.0, leg_label='short_call'),
            ContractSpecification('P', tenor, notional=-1.0, leg_label='short_put'),
        ]
        return cls(name, legs, roll_scheduler, sizing, engine)

    @classmethod
    def straddle(cls, name, tenor, roll_scheduler, sizing, engine=None):
        '''Long ATM straddle : long call + long put.'''
        legs = [
            ContractSpecification('C', tenor, notional=1.0, leg_label='long_call'),
            ContractSpecification('P', tenor, notional=1.0, leg_label='long_put'),
        ]
        return cls(name, legs, roll_scheduler, sizing, engine)

    @classmethod
    def ratio_spread(cls, name, option_type, tenor, long_delta, short_delta, ratio,
                     roll_scheduler, sizing, engine=None):
        '''Ratio spread : long 1 × delta1, short ratio × delta2 (même type).'''
        legs = [
            ContractSpecification(option_type, tenor, strike_type='DELTA',
                                  delta_target=long_delta,  notional=1.0),
            ContractSpecification(option_type, tenor, strike_type='DELTA',
                                  delta_target=short_delta, notional=-ratio),
        ]
        return cls(name, legs, roll_scheduler, sizing, engine)

    @classmethod
    def calendar_spread(cls, name, option_type, strike_type, near_tenor, far_tenor,
                        roll_scheduler, sizing, strike_value=None, engine=None):
        '''Calendar spread : short near-dated, long far-dated.'''
        legs = [
            ContractSpecification(option_type, near_tenor, strike_type=strike_type,
                                  strike_value=strike_value, notional=-1.0),
            ContractSpecification(option_type, far_tenor,  strike_type=strike_type,
                                  strike_value=strike_value, notional=1.0),
        ]
        return cls(name, legs, roll_scheduler, sizing, engine)
