'''
app.py – Interface Streamlit du FX Option Backtester
Lancer avec : streamlit run fx_backtester/app.py
'''

import warnings
warnings.filterwarnings('ignore')

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats as scipy_stats

from utils.data_loader import MarketDataBundle
from market_data.interest_rate_curve import InterestRateCurveFactory
from market_data.forward_curve import ForwardCurveFactory
from market_data.vol_surface import VolSurfaceFactory
from pricing.pricing_engine import PricingEngine
from strategy.roll_scheduler import RollScheduler
from strategy.sizing_designer import SizingDesigner
from strategy.strategy_designer import StrategyDesigner
from strategy.signal import build_signal_from_bundle
from backtest.strategy_time_aggregator import StrategyTimeAggregator
from backtest.analytics import (
    sharpe_ratio, sortino_ratio, max_drawdown,
    calmar_ratio, var_historical, cvar_historical, omega_ratio,
)

# ── Config ───────────────────────────────────────────────────────────────────
from pathlib import Path
DATA_DIR = Path(__file__).resolve().parent / 'data'
COLORS   = ['#00C9A7', '#FF6B6B', '#4D96FF', '#FFD93D', '#C77DFF']
GREEK_C  = {'Delta': '#4D96FF', 'Gamma': '#00C9A7', 'Vega': '#FFD93D', 'Theta': '#FF6B6B'}
TEMPLATE = 'plotly_dark'

st.set_page_config(page_title='FX Option Backtester', page_icon='📈',
                   layout='wide', initial_sidebar_state='expanded')


# ── Helpers ──────────────────────────────────────────────────────────────────

def daily_pnl(df):
    '''P&L journalier total depuis un DataFrame de résultats.'''
    return (df.get('option_pnl', 0) + df.get('hedge_pnl', 0) +
            df.get('premium_cashflow', 0)).fillna(0)


def shade_regimes(fig, sig_range, row=1):
    '''Colorie les régimes HIGH_VOL (rouge) et LOW_VOL (vert) sur un panel.'''
    for regime, color in [('HIGH_VOL', 'rgba(255,107,107,0.13)'),
                           ('LOW_VOL',  'rgba(0,201,167,0.13)')]:
        mask = sig_range['regime'] == regime
        if not mask.any():
            continue
        diff = mask.astype(int).diff().fillna(0)
        starts = sig_range.index[diff ==  1].tolist()
        ends   = sig_range.index[diff == -1].tolist()
        if mask.iloc[0]:  starts = [sig_range.index[0]] + starts
        if mask.iloc[-1]: ends   = ends + [sig_range.index[-1]]
        for s, e in zip(starts, ends):
            fig.add_vrect(x0=s, x1=e, fillcolor=color,
                          layer='below', line_width=0, row=row, col=1)
    return fig


# ── Cache ────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner='Chargement des données…')
def load_engine(pair):
    '''Charge et construit le PricingEngine pour une paire donnée.'''
    bundle = MarketDataBundle(DATA_DIR, pair=pair,
                              foreign_ccy=pair[:3].upper(),
                              domestic_ccy=pair[3:].upper())
    rf  = InterestRateCurveFactory(bundle.rate_foreign,  currency=pair[:3].upper())
    rd  = InterestRateCurveFactory(bundle.rate_domestic, currency=pair[3:].upper())
    fwd = ForwardCurveFactory(bundle.forward, bundle.spot)
    vol = VolSurfaceFactory(bundle.vol_surface)
    return bundle, PricingEngine(vol, fwd, rf, rd)


@st.cache_data(show_spinner='Calcul du backtest…', ttl=900)
def run_backtest(pair, strategy_names, start_str, end_str, roll_freq,
                 notional, tenor, use_signal, signal_mode,
                 sig_lookback, sig_threshold, sig_min_hold):
    '''Lance le backtest et retourne les résultats, le résumé et le signal.'''
    bundle, engine = load_engine(pair)
    start  = pd.Timestamp(start_str)
    end    = pd.Timestamp(end_str)
    dates  = bundle.common_dates[(bundle.common_dates >= start) &
                                  (bundle.common_dates <= end)]
    if len(dates) < 10:
        return None, None, None, None

    roll   = RollScheduler(roll_freq, start, end, custom_calendar=bundle.common_dates)
    sizing = SizingDesigner(mode='FIXED_NOTIONAL', base_notional=notional)
    signal = build_signal_from_bundle(bundle, tenor=tenor, lookback=sig_lookback,
                                       threshold=sig_threshold, signal_mode=signal_mode,
                                       min_hold_days=sig_min_hold) if use_signal else None

    strategies, sig_map = [], {}
    for sname in strategy_names:
        if sname == 'Short Straddle':
            s = StrategyDesigner.short_straddle(f'Short Straddle {tenor}', tenor, roll, sizing, engine)
        elif sname == 'Long Straddle':
            s = StrategyDesigner.straddle(f'Long Straddle {tenor}', tenor, roll, sizing, engine)
        elif sname == 'Ratio Spread (Call)':
            s = StrategyDesigner.ratio_spread(f'Ratio Spread {tenor}', 'C', tenor,
                                               0.50, 0.25, 2, roll, sizing, engine)
        elif sname == 'Calendar Spread':
            far = tenor if tenor != '1M' else '3M'
            s = StrategyDesigner.calendar_spread(f'Calendar Spread 1M/{far}', 'C', 'ATM',
                                                  '1M', far, roll, sizing, engine=engine)
        else:
            continue
        strategies.append(s)
        if signal:
            sig_map[s.name] = signal

    if not strategies:
        return None, None, None, None

    agg     = StrategyTimeAggregator(strategies, dates, engine, bundle.spot, signals=sig_map)
    results = agg.run(verbose=False)
    summary = agg.performance_summary()
    return results, summary, bundle.spot, signal.to_dataframe() if signal else None


# ── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown('## ⚙️ Configuration')

    pair = st.selectbox('Paire FX', ['eurusd', 'eurnok', 'usdgbp', 'usdjpy'],
                        format_func=str.upper)

    st.markdown('---')
    st.markdown('### 📅 Période')
    c1, c2 = st.columns(2)
    start_date = c1.date_input('Début', value=pd.Timestamp('2020-01-02'),
                                min_value=pd.Timestamp('2007-01-01'))
    end_date   = c2.date_input('Fin',   value=pd.Timestamp('2024-01-01'),
                                min_value=pd.Timestamp('2007-01-01'))

    st.markdown('---')
    st.markdown('### 🎯 Stratégie')
    strategy_choices = st.multiselect(
        'Stratégies actives',
        ['Short Straddle', 'Long Straddle', 'Ratio Spread (Call)', 'Calendar Spread'],
        default=['Short Straddle'])
    tenor     = st.selectbox('Tenor', ['1M', '2M', '3M', '6M', '1Y'], index=2)
    roll_freq = st.selectbox('Fréquence de roll', ['monthly', 'weekly', 'quarterly'])
    notional  = st.number_input('Notionnel (devise étrangère)', min_value=100_000,
                                 max_value=100_000_000, value=1_000_000,
                                 step=100_000, format='%d')

    st.markdown('---')
    st.markdown('### 📡 Signal')
    use_signal    = st.toggle('Activer le signal vol-régime', value=True)
    signal_mode   = st.selectbox('Mode signal', ['SHORT_VOL', 'LONG_VOL', 'ALWAYS']) if use_signal else 'ALWAYS'
    sig_lookback  = st.slider('Lookback (jours)', 21, 252, 63)   if use_signal else 63
    sig_threshold = st.slider('Seuil z-score', 0.25, 2.0, 0.75, 0.05) if use_signal else 0.75
    sig_min_hold  = st.slider('Min hold (jours)', 1, 30, 5)      if use_signal else 5

    st.markdown('---')
    run_btn = st.button('▶ Lancer le backtest', type='primary', use_container_width=True)


# ── Page header ──────────────────────────────────────────────────────────────

st.title('📈 FX Option Backtester')
st.caption('Garman-Kohlhagen · Delta hedging quotidien · Attribution Greeks · Signal vol-régime')

if not run_btn:
    st.info('👈 Configurez le backtest dans la barre latérale puis cliquez sur **▶ Lancer**.')
    st.markdown('''
### Architecture du projet
| Fichier | Classe | Rôle |
|---|---|---|
| `utils/data_loader.py` | `MarketDataBundle` | Ingestion Parquet |
| `market_data/interest_rate_curve.py` | `InterestRateCurve` | Courbe de taux, interp. linéaire |
| `market_data/forward_curve.py` | `ForwardCurve` | Forward points → outright |
| `market_data/vol_surface.py` | `VolSurface`, `VolSmile` | Cubic spline (strike), linéaire (tenor) |
| `pricing/pricing_engine.py` | `PricingEngine` | Garman-Kohlhagen + Greeks |
| `strategy/contract_specification.py` | `ContractSpecification` | Définition d'une jambe |
| `strategy/roll_scheduler.py` | `RollScheduler` | Calendrier de rolls |
| `strategy/sizing_designer.py` | `SizingDesigner` | Sizing (fixe / prime / vol-target) |
| `strategy/strategy_designer.py` | `StrategyDesigner` | Straddle, Ratio Spread, Calendar |
| `strategy/signal.py` | `VolRegimeSignal` | Signal z-score ATM vol |
| `backtest/strategy_time_aggregator.py` | `StrategyTimeAggregator` | Boucle @StandardDate / @RollDate |
| `backtest/cash_management.py` | `CashManagement` | Ledger P&L + delta hedge |
| `backtest/analytics.py` | fonctions | Sharpe, Sortino, VaR, CVaR… |
    ''')
    st.stop()

if not strategy_choices:
    st.warning('Sélectionnez au moins une stratégie.')
    st.stop()

# ── Exécution ────────────────────────────────────────────────────────────────

results, summary, spot_df, sig_df = run_backtest(
    pair=pair, strategy_names=tuple(strategy_choices),
    start_str=str(start_date), end_str=str(end_date),
    roll_freq=roll_freq, notional=notional, tenor=tenor,
    use_signal=use_signal, signal_mode=signal_mode,
    sig_lookback=sig_lookback, sig_threshold=sig_threshold,
    sig_min_hold=sig_min_hold)

if results is None:
    st.error('Pas assez de données sur la période. Élargissez la plage de dates.')
    st.stop()

spot_range = spot_df.copy()
spot_range['DATE'] = pd.to_datetime(spot_range['DATE'])
spot_range = spot_range[(spot_range['DATE'] >= pd.Timestamp(start_date)) &
                         (spot_range['DATE'] <= pd.Timestamp(end_date))]


# ── Tabs ─────────────────────────────────────────────────────────────────────

t1, t2, t3, t4, t5, t6 = st.tabs([
    '📊 Performance', '📡 Signal', '🔬 Greeks',
    '📉 Distribution', '🌊 Vol Surface', '🗃️ Données',
])


# ════════════════════════════════════════════════════════════════════════════
# TAB 1 – PERFORMANCE
# ════════════════════════════════════════════════════════════════════════════
with t1:
    # KPI cards
    cols = st.columns(len(results))
    for i, (name, df) in enumerate(results.items()):
        pnl = daily_pnl(df)
        cum = pnl.cumsum()
        with cols[i]:
            st.metric(name, f'{cum.iloc[-1]:+,.0f}', f'Sharpe {sharpe_ratio(pnl):.2f}')
            st.metric('Sortino',     f'{sortino_ratio(pnl):.2f}')
            st.metric('Max DD',      f'{max_drawdown(cum):,.0f}')
            st.metric('Win Rate',    f'{(pnl > 0).mean():.1%}')
            st.metric('Calmar',      f'{calmar_ratio(pnl):.2f}')

    st.markdown('---')

    # Graphique 3 panneaux : P&L cumulatif / Drawdown / Spot
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True,
                        row_heights=[0.55, 0.25, 0.20], vertical_spacing=0.03,
                        subplot_titles=('P&L cumulatif', 'Drawdown', f'{pair.upper()} Spot'))

    for i, (name, df) in enumerate(results.items()):
        pnl = daily_pnl(df)
        cum = pnl.cumsum()
        dd  = cum - cum.cummax()
        c   = COLORS[i % len(COLORS)]
        fig.add_trace(go.Scatter(x=cum.index, y=cum.values, name=name,
                                  line=dict(color=c, width=2)), row=1, col=1)
        fig.add_trace(go.Scatter(x=dd.index, y=dd.values, fill='tozeroy',
                                  line=dict(color=c, width=1), opacity=0.4,
                                  showlegend=False), row=2, col=1)

    # Overlay des régimes sur le P&L
    if sig_df is not None:
        sr = sig_df[(sig_df.index >= pd.Timestamp(start_date)) &
                    (sig_df.index <= pd.Timestamp(end_date))]
        fig = shade_regimes(fig, sr, row=1)

    fig.add_trace(go.Scatter(x=spot_range['DATE'],
                              y=spot_range['SPOT'].astype(float),
                              name='Spot', line=dict(color='#ccc', width=1.2)),
                  row=3, col=1)

    fig.update_layout(height=620, template=TEMPLATE,
                      legend=dict(orientation='h', y=1.04),
                      margin=dict(t=60, b=20))
    st.plotly_chart(fig, use_container_width=True)

    # Tableau métriques
    st.markdown('### Métriques complètes')
    rows_t = []
    for name, df in results.items():
        pnl = daily_pnl(df)
        cum = pnl.cumsum()
        rows_t.append({'Stratégie': name,
            'P&L total':  f'{cum.iloc[-1]:+,.0f}',
            'P&L ann.':   f'{pnl.mean()*252:+,.0f}',
            'Vol ann.':   f'{pnl.std()*np.sqrt(252):,.0f}',
            'Sharpe':     f'{sharpe_ratio(pnl):.3f}',
            'Sortino':    f'{sortino_ratio(pnl):.3f}',
            'Calmar':     f'{calmar_ratio(pnl):.3f}',
            'Max DD':     f'{max_drawdown(cum):,.0f}',
            'VaR 95%':    f'{var_historical(pnl):.0f}',
            'CVaR 95%':   f'{cvar_historical(pnl):.0f}',
            'Omega':      f'{omega_ratio(pnl):.3f}',
            'Win Rate':   f'{(pnl>0).mean():.1%}',
            'Skew':       f'{pnl.skew():.3f}',
            'Kurt':       f'{pnl.kurt():.3f}',
        })
    st.dataframe(pd.DataFrame(rows_t).set_index('Stratégie'), use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 2 – SIGNAL
# ════════════════════════════════════════════════════════════════════════════
with t2:
    st.markdown('### Signal vol-régime')
    if sig_df is None:
        st.info('Signal désactivé.')
    else:
        sr = sig_df[(sig_df.index >= pd.Timestamp(start_date)) &
                    (sig_df.index <= pd.Timestamp(end_date))].copy()
        total  = len(sr)
        active = int(sr['active'].sum())

        c1, c2, c3, c4 = st.columns(4)
        c1.metric('Jours totaux',   f'{total:,}')
        c2.metric('Jours actifs',   f'{active:,} ({active/total:.0%})')
        c3.metric('Jours HIGH_VOL', f'{(sr["regime"]=="HIGH_VOL").sum():,}')
        c4.metric('Jours LOW_VOL',  f'{(sr["regime"]=="LOW_VOL").sum():,}')

        # 3 panneaux : vol ATM + z-score + actif
        fig_s = make_subplots(rows=3, cols=1, shared_xaxes=True,
                              row_heights=[0.45, 0.30, 0.25], vertical_spacing=0.04,
                              subplot_titles=(f'ATM {tenor} Vol + MA {sig_lookback}j',
                                             'Z-score (seuil)', 'Position active'))

        fig_s.add_trace(go.Scatter(x=sr.index, y=sr['atm_vol']*100,
                                    name='ATM Vol', line=dict(color='#4D96FF', width=1.5)), row=1, col=1)
        fig_s.add_trace(go.Scatter(x=sr.index, y=sr['vol_ma']*100,
                                    name=f'MA {sig_lookback}j',
                                    line=dict(color='#FFD93D', width=1.5, dash='dot')), row=1, col=1)
        fig_s = shade_regimes(fig_s, sr, row=1)

        fig_s.add_trace(go.Scatter(x=sr.index, y=sr['vol_zscore'],
                                    name='Z-score', line=dict(color='#C77DFF', width=1.5)), row=2, col=1)
        fig_s.add_hline(y= sig_threshold, line_dash='dash', line_color='#FF6B6B', row=2, col=1)
        fig_s.add_hline(y=-sig_threshold, line_dash='dash', line_color='#00C9A7', row=2, col=1)
        fig_s.add_hline(y=0, line_dash='dot', line_color='white', opacity=0.2, row=2, col=1)

        fig_s.add_trace(go.Scatter(x=sr.index, y=sr['active'].astype(int),
                                    fill='tozeroy', name='Actif',
                                    line=dict(color='#00C9A7', width=1),
                                    fillcolor='rgba(0,201,167,0.25)'), row=3, col=1)

        fig_s.update_layout(height=580, template=TEMPLATE,
                             legend=dict(orientation='h', y=1.04),
                             margin=dict(t=60, b=20))
        st.plotly_chart(fig_s, use_container_width=True)

        # Entrées / sorties sur P&L
        st.markdown('#### Marqueurs entrée / sortie sur le P&L cumulatif')
        sel = st.selectbox('Stratégie', list(results.keys()))
        pnl_s = daily_pnl(results[sel]).cumsum()
        diff  = sr['active'].astype(int).diff().fillna(0)
        entries = sr.index[diff ==  1]
        exits   = sr.index[diff == -1]

        fig_e = go.Figure()
        fig_e.add_trace(go.Scatter(x=pnl_s.index, y=pnl_s.values,
                                    name='P&L cumulatif',
                                    line=dict(color=COLORS[0], width=2)))
        fig_e.add_trace(go.Scatter(
            x=entries,
            y=[float(pnl_s.asof(e)) if e >= pnl_s.index[0] else None for e in entries],
            mode='markers', name='Entrée ▲',
            marker=dict(symbol='triangle-up', size=11, color='#00C9A7',
                        line=dict(color='white', width=1))))
        fig_e.add_trace(go.Scatter(
            x=exits,
            y=[float(pnl_s.asof(e)) if e >= pnl_s.index[0] else None for e in exits],
            mode='markers', name='Sortie ▼',
            marker=dict(symbol='triangle-down', size=11, color='#FF6B6B',
                        line=dict(color='white', width=1))))
        fig_e.update_layout(height=360, template=TEMPLATE,
                             legend=dict(orientation='h'),
                             margin=dict(t=30, b=20))
        st.plotly_chart(fig_e, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 3 – GREEKS
# ════════════════════════════════════════════════════════════════════════════
with t3:
    st.markdown('### Attribution P&L par Greek')
    for name, df in results.items():
        st.markdown(f'#### {name}')
        gcols = [c for c in ['delta_pnl', 'gamma_pnl', 'vega_pnl', 'theta_pnl'] if c in df.columns]
        if not gcols:
            st.info('Pas de données Greeks.')
            continue
        gdf = df[gcols].rename(columns=lambda c: c.replace('_pnl', '').capitalize())

        ca, cb = st.columns(2)

        # Barres mensuelles empilées
        monthly = gdf.resample('ME').sum()
        fig_b = go.Figure()
        for g in monthly.columns:
            fig_b.add_trace(go.Bar(x=monthly.index, y=monthly[g], name=g,
                                    marker_color=GREEK_C.get(g)))
        fig_b.update_layout(barmode='stack', template=TEMPLATE, height=320,
                             title='P&L mensuel (empilé)',
                             legend=dict(orientation='h', y=1.1),
                             margin=dict(t=50, b=20))
        ca.plotly_chart(fig_b, use_container_width=True)

        # Cumulatif
        fig_l = go.Figure()
        for g in gdf.cumsum().columns:
            fig_l.add_trace(go.Scatter(x=gdf.cumsum().index, y=gdf.cumsum()[g],
                                        name=g, line=dict(color=GREEK_C.get(g), width=2)))
        fig_l.update_layout(template=TEMPLATE, height=320, title='P&L cumulatif par Greek',
                             legend=dict(orientation='h', y=1.1), margin=dict(t=50, b=20))
        cb.plotly_chart(fig_l, use_container_width=True)

        # Waterfall
        tot = gdf.sum()
        fig_w = go.Figure(go.Waterfall(
            x=list(tot.index) + ['Net'],
            y=list(tot.values) + [tot.sum()],
            measure=['relative'] * len(tot) + ['total'],
            increasing=dict(marker_color='#00C9A7'),
            decreasing=dict(marker_color='#FF6B6B'),
            totals=dict(marker_color='#4D96FF')))
        fig_w.update_layout(template=TEMPLATE, height=280,
                             title='Waterfall total par Greek',
                             margin=dict(t=50, b=20))
        st.plotly_chart(fig_w, use_container_width=True)
        st.markdown('---')


# ════════════════════════════════════════════════════════════════════════════
# TAB 4 – DISTRIBUTION
# ════════════════════════════════════════════════════════════════════════════
with t4:
    st.markdown('### Distribution du P&L journalier')
    for name, df in results.items():
        st.markdown(f'#### {name}')
        pnl = daily_pnl(df)
        v95, cv95, v99 = var_historical(pnl,.95), cvar_historical(pnl,.95), var_historical(pnl,.99)

        ca, cb = st.columns([3, 2])

        # Histogramme + VaR
        fig_h = go.Figure()
        fig_h.add_trace(go.Histogram(x=pnl.values, nbinsx=80,
                                      marker_color='#4D96FF', opacity=0.8))
        for val, lbl, clr in [(-v95, f'VaR 95%: {v95:,.0f}', '#FFD93D'),
                                (-cv95, f'CVaR 95%: {cv95:,.0f}', '#FF6B6B'),
                                (-v99, f'VaR 99%: {v99:,.0f}', '#C77DFF')]:
            fig_h.add_vline(x=val, line_dash='dash', line_color=clr,
                             annotation_text=lbl)
        fig_h.update_layout(template=TEMPLATE, height=340,
                             title='Histogramme + Risk metrics',
                             margin=dict(t=50, b=20))
        ca.plotly_chart(fig_h, use_container_width=True)

        # Q-Q plot
        sp = np.sort(pnl.dropna().values)
        th = scipy_stats.norm.ppf(np.linspace(0.01, 0.99, len(sp)),
                                   pnl.mean(), pnl.std())
        fig_q = go.Figure()
        fig_q.add_trace(go.Scatter(x=th, y=sp, mode='markers',
                                    marker=dict(color='#00C9A7', size=3, opacity=0.5)))
        mn, mx = min(th[0], sp[0]), max(th[-1], sp[-1])
        fig_q.add_trace(go.Scatter(x=[mn, mx], y=[mn, mx],
                                    line=dict(color='#FF6B6B', dash='dash')))
        fig_q.update_layout(template=TEMPLATE, height=340, title='Q-Q Plot vs Normale',
                             xaxis_title='Théorique', yaxis_title='Empirique',
                             margin=dict(t=50, b=20))
        cb.plotly_chart(fig_q, use_container_width=True)

        # Rolling Sharpe + P&L mensuel
        fig_rs = make_subplots(rows=1, cols=2,
                                subplot_titles=('Sharpe glissant 63j', 'P&L mensuel'))
        rs = pnl.rolling(63).apply(lambda x: x.mean()/x.std()*np.sqrt(252) if x.std() > 0 else np.nan)
        mp = pnl.resample('ME').sum()
        fig_rs.add_trace(go.Scatter(x=rs.index, y=rs.values,
                                     line=dict(color='#FFD93D', width=1.5)), row=1, col=1)
        fig_rs.add_hline(y=0, line_dash='dot', line_color='white', opacity=0.3, row=1, col=1)
        fig_rs.add_trace(go.Bar(x=mp.index, y=mp.values,
                                 marker_color=['#00C9A7' if v >= 0 else '#FF6B6B'
                                               for v in mp.values]), row=1, col=2)
        fig_rs.update_layout(template=TEMPLATE, height=270, showlegend=False,
                              margin=dict(t=40, b=20))
        st.plotly_chart(fig_rs, use_container_width=True)
        st.markdown('---')


# ════════════════════════════════════════════════════════════════════════════
# TAB 5 – VOL SURFACE
# ════════════════════════════════════════════════════════════════════════════
with t5:
    st.markdown('### Surface de volatilité implicite')
    bundle, engine = load_engine(pair)

    # Sélection date snapshot
    vol_dates = pd.to_datetime(sorted(bundle.vol_surface['DATE'].unique()))
    in_range  = vol_dates[(vol_dates >= pd.Timestamp(start_date)) &
                           (vol_dates <= pd.Timestamp(end_date))]
    if len(in_range) == 0:
        in_range = vol_dates[-60:]

    snap_str  = st.select_slider('Date snapshot',
                                  options=[str(d.date()) for d in in_range[-150:]],
                                  value=str(in_range[-1].date()))
    snap      = pd.Timestamp(snap_str)
    vs        = bundle.vol_surface[bundle.vol_surface['DATE'] == snap].copy()
    vs        = vs.dropna(subset=['STRIKE', 'VOL', 'T_YEARS'])
    vs        = vs[vs['T_YEARS'] > 0]
    spot_now  = engine.spot(snap)

    # Surface 3D
    tenors_u  = np.sort(vs['T_YEARS'].unique())
    strikes_u = np.sort(vs['STRIKE'].unique())
    strikes_p = strikes_u[(strikes_u >= spot_now * 0.82) & (strikes_u <= spot_now * 1.18)]

    if len(tenors_u) > 1 and len(strikes_p) > 1:
        vs_obj = engine.vol_sf.get(snap)
        Z = np.array([[vs_obj.vol(k, t) * 100 for k in strikes_p] for t in tenors_u])
        fig_3d = go.Figure(go.Surface(x=strikes_p, y=tenors_u, z=Z,
                                       colorscale='Viridis',
                                       colorbar=dict(title='IV (%)')))
        fig_3d.update_layout(title=f'{pair.upper()} Vol Surface – {snap.date()}',
                              scene=dict(xaxis_title='Strike',
                                         yaxis_title='Maturité (ans)',
                                         zaxis_title='IV (%)'),
                              template=TEMPLATE, height=520, margin=dict(t=60))
        st.plotly_chart(fig_3d, use_container_width=True)

    ca, cb = st.columns(2)

    # Term structure ATM
    atm = vs[vs['TYPE'] == 'ATM'].groupby('T_YEARS')['VOL'].mean() * 100
    if not atm.empty:
        fig_ts = go.Figure()
        fig_ts.add_trace(go.Scatter(x=atm.index, y=atm.values,
                                     mode='lines+markers',
                                     line=dict(color='#00C9A7', width=2),
                                     marker=dict(size=7)))
        fig_ts.update_layout(template=TEMPLATE, height=300, title='Term structure ATM',
                              xaxis_title='Maturité (ans)', yaxis_title='IV (%)',
                              margin=dict(t=50, b=20))
        ca.plotly_chart(fig_ts, use_container_width=True)

    # Smile par tenor
    tenor_list = sorted(vs['Tenor'].unique(), key=lambda x: (len(x), x))
    sel_tenor  = cb.selectbox('Tenor (smile)', tenor_list,
                               index=min(4, len(tenor_list) - 1))
    smile = vs[vs['Tenor'] == sel_tenor].sort_values('STRIKE')
    if not smile.empty:
        fig_sm = go.Figure()
        for ot, clr in [('C', '#4D96FF'), ('P', '#FF6B6B'), ('ATM', '#FFD93D')]:
            sub = smile[smile['TYPE'] == ot]
            if not sub.empty:
                fig_sm.add_trace(go.Scatter(x=sub['STRIKE'], y=sub['VOL']*100,
                                             mode='lines+markers', name=ot,
                                             line=dict(color=clr, width=2),
                                             marker=dict(size=6)))
        fig_sm.add_vline(x=spot_now, line_dash='dash', line_color='white',
                          opacity=0.5, annotation_text='Spot')
        fig_sm.update_layout(template=TEMPLATE, height=300,
                              title=f'Smile – {sel_tenor}',
                              xaxis_title='Strike', yaxis_title='IV (%)',
                              margin=dict(t=50, b=20))
        cb.plotly_chart(fig_sm, use_container_width=True)

    # Historique vol ATM 1M
    st.markdown('#### Historique vol ATM 1M')
    hatm = bundle.vol_surface[(bundle.vol_surface['TYPE'] == 'ATM') &
                               (bundle.vol_surface['Tenor'] == '1M')].copy()
    hatm['DATE'] = pd.to_datetime(hatm['DATE'])
    hatm = hatm[(hatm['DATE'] >= pd.Timestamp(start_date)) &
                (hatm['DATE'] <= pd.Timestamp(end_date))].sort_values('DATE')
    if not hatm.empty:
        fig_hv = go.Figure()
        fig_hv.add_trace(go.Scatter(x=hatm['DATE'], y=hatm['VOL']*100,
                                     fill='tozeroy', name='ATM 1M Vol',
                                     line=dict(color='#4D96FF', width=1.5),
                                     fillcolor='rgba(77,150,255,0.15)'))
        if sig_df is not None:
            sr2 = sig_df[(sig_df.index >= pd.Timestamp(start_date)) &
                         (sig_df.index <= pd.Timestamp(end_date))]
            fig_hv = shade_regimes(fig_hv, sr2, row=None)
        fig_hv.update_layout(template=TEMPLATE, height=260,
                              xaxis_title='Date', yaxis_title='ATM 1M Vol (%)',
                              margin=dict(t=30, b=20))
        st.plotly_chart(fig_hv, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 6 – DONNÉES BRUTES
# ════════════════════════════════════════════════════════════════════════════
with t6:
    st.markdown('### Données brutes')
    for name, df in results.items():
        with st.expander(f'📄 {name}  ({len(df):,} lignes)'):
            disp = df.copy()
            for col in disp.select_dtypes('float').columns:
                disp[col] = disp[col].round(6)
            st.dataframe(disp, use_container_width=True, height=300)
            st.download_button(f'⬇ Télécharger {name}.csv',
                                disp.to_csv().encode(),
                                f"{name.replace(' ', '_')}.csv", 'text/csv')
    if sig_df is not None:
        with st.expander('📡 Signal data'):
            sd = sig_df.copy()
            sd['régime'] = sd['regime'].map({'HIGH_VOL': '🔴 HIGH', 'LOW_VOL': '🟢 LOW', 'NEUTRAL': '🟡 NEUTRAL'})
            st.dataframe(sd, use_container_width=True, height=300)
            st.download_button('⬇ signal.csv', sd.to_csv().encode(), 'signal.csv', 'text/csv')
