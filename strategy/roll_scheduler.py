import pandas as pd
import calendar


class RollScheduler:
    '''Génère les dates de roll selon une fréquence donnée.'''

    FREQ_MAP = {'daily': 'B', 'weekly': 'W-MON', 'monthly': 'MS', 'quarterly': 'QS'}

    def __init__(self, frequency, start_date, end_date, custom_calendar=None):
        '''
        frequency : "daily" | "weekly" | "monthly" | "quarterly"
        custom_calendar : DatetimeIndex de jours valides (optionnel)
        '''
        self.frequency = frequency
        self.start = pd.Timestamp(start_date).normalize()
        self.end   = pd.Timestamp(end_date).normalize()
        self._dates = self._build(custom_calendar)

    def _build(self, cal):
        freq = self.FREQ_MAP.get(self.frequency)
        dates = pd.date_range(self.start, self.end, freq=freq).normalize()
        # Pour monthly/quarterly, aligne sur le premier jour ouvré du mois
        if self.frequency in ('monthly', 'quarterly'):
            dates = pd.DatetimeIndex([_next_bday(d) for d in dates])
        if cal is not None:
            dates = dates[dates.isin(pd.DatetimeIndex(cal).normalize())]
        return dates.sort_values().drop_duplicates()

    @property
    def roll_dates(self):
        return self._dates

    def is_roll_date(self, date):
        return pd.Timestamp(date).normalize() in self._dates

    def next_roll(self, date):
        fut = self._dates[self._dates > pd.Timestamp(date).normalize()]
        return fut[0] if len(fut) else None


def _next_bday(d):
    '''Avance au prochain jour ouvré si d tombe un weekend.'''
    while d.weekday() >= 5:
        d += pd.Timedelta(days=1)
    return d
