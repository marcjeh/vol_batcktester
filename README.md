# FX Option Backtester

Moteur de backtesting pour options de change (FX), avec pricing Garman-Kohlhagen, delta hedging quotidien, stratégies multi-jambes et interface Streamlit.

---

## Installation

```bash
pip install streamlit plotly pandas pyarrow scipy numpy
```

## Lancement

```bash
streamlit run fx_backtester/app.py
```

---

## Structure du projet

```
fx_backtester/
├── app.py                              ← Interface Streamlit
│
├── utils/
│   └── data_loader.py                  ← Ingestion des fichiers Parquet
│
├── market_data/
│   ├── interest_rate_curve.py          ← Courbe de taux (interp. linéaire)
│   ├── forward_curve.py                ← Courbe forward (points → outright)
│   └── vol_surface.py                  ← Surface de vol (cubic spline / linéaire)
│
├── pricing/
│   └── pricing_engine.py               ← Garman-Kohlhagen + Greeks
│
├── strategy/
│   ├── contract_specification.py       ← Spécification d'une jambe
│   ├── roll_scheduler.py               ← Calendrier de rolls
│   ├── sizing_designer.py              ← Calcul du notionnel
│   ├── strategy_designer.py            ← Assemblage multi-jambes
│   └── signal.py                       ← Signal vol-régime (z-score ATM)
│
└── backtest/
    ├── strategy_time_aggregator.py     ← Boucle principale du backtest
    ├── cash_management.py              ← Ledger P&L + delta hedge
    └── analytics.py                    ← Métriques de performance
```

---

## Données attendues

Cinq fichiers Parquet par paire FX, dans le même répertoire :

| Fichier | Contenu |
|---|---|
| `{pair}_spot.parquet` | Prix spot journalier |
| `{pair}_forwardcurve.parquet` | Points forward par tenor |
| `{pair}_depocurve1.parquet` | Courbe de taux devise étrangère |
| `{pair}_depocurve2.parquet` | Courbe de taux devise domestique |
| `{pair}_volatilitysurface.parquet` | Surface de vol implicite |

Les taux sont en pourcentage (ex : `3.5` → converti en `0.035`).  
Les points forward sont en pips (facteur `1e-4` pour EURUSD).

---

## Modèle de pricing

**Garman-Kohlhagen** pour options FX européennes :

```
d1 = [ln(S/K) + (rd - rf + σ²/2) · T] / (σ · √T)
d2 = d1 - σ · √T

Call : C = S · e^(-rf·T) · N(d1) - K · e^(-rd·T) · N(d2)
Put  : P = K · e^(-rd·T) · N(-d2) - S · e^(-rf·T) · N(-d1)
```

Greeks calculés : **Δ, Γ, Vega, Θ** (par jour calendaire).

---

## Interpolation

| Dimension | Méthode |
|---|---|
| Strike (vol surface) | Cubic spline (intérieur) + linéaire (extrapolation) |
| Tenor (vol surface) | Linéaire |
| Courbes de taux | Linéaire |
| Courbe forward | Linéaire |

---

## Stratégies disponibles

| Stratégie | Description |
|---|---|
| **Short Straddle** | Short call ATM + short put ATM, même expiry |
| **Long Straddle** | Long call ATM + long put ATM, même expiry |
| **Ratio Spread** | Long 1 × 50Δ call, short 2 × 25Δ call |
| **Calendar Spread** | Short near-dated, long far-dated (même type) |

Chaque stratégie supporte :
- Fréquence de roll : `daily`, `weekly`, `monthly`, `quarterly`
- Sizing : notionnel fixe, prime cible, ou vol-target
- Delta hedging quotidien (coûts de transaction paramétrables)

---

## Signal d'entrée / sortie

Basé sur le **z-score de la vol ATM 1M** sur une fenêtre glissante :

```
z = (vol_ATM - MA) / std
```

| Régime | Condition | Couleur |
|---|---|---|
| `HIGH_VOL` | z > seuil | 🔴 |
| `LOW_VOL` | z < -seuil | 🟢 |
| `NEUTRAL` | sinon | 🟡 |

Modes disponibles : `SHORT_VOL` (entrer en HIGH_VOL), `LONG_VOL` (entrer en LOW_VOL), `ALWAYS` (toujours actif).

---

## Métriques de performance

| Métrique | Description |
|---|---|
| Sharpe | Rendement annualisé / volatilité annualisée |
| Sortino | Rendement annualisé / volatilité des pertes |
| Calmar | Rendement annualisé / drawdown maximum |
| Max Drawdown | Perte maximale pic → creux |
| VaR 95% / 99% | Value-at-Risk historique |
| CVaR 95% | Expected Shortfall historique |
| Omega | Gains pondérés / pertes pondérées |
| Win Rate | % de jours positifs |

---

## Interface Streamlit

6 onglets :

| Onglet | Contenu |
|---|---|
| 📊 Performance | KPIs, P&L cumulatif, drawdown, spot, tableau métriques |
| 📡 Signal | Vol ATM, z-score, régimes, marqueurs entrée ▲ / sortie ▼ |
| 🔬 Greeks | Barres mensuelles, cumulatif, waterfall par Greek |
| 📉 Distribution | Histogramme, VaR/CVaR, Q-Q plot, Sharpe glissant |
| 🌊 Vol Surface | Surface 3D, term structure ATM, smile par tenor |
| 🗃️ Données | Tableaux téléchargeables en CSV |