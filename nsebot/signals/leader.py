"""L1 — swing (CNC) pullback in a momentum leader, held up to 30 sessions.

The swing sleeve's design after S5 failed its walk-forward gate (Dec 2026),
chosen on discovery data only by the swing lab (nsebot/research/swing_lab.py
and swing_lab2.py); the rules and why each is there are in
config.LeaderSignalConfig.

Two steps, because two of the rules need the whole market at once:

  features(df)        per stock: EMAs, ATR, liquidity, 12-1 momentum, the
                      pullback bar, the stop
  prepare(feats, d)   across stocks, per session: the momentum percentile
                      among liquid stocks, the equal-weight market filter,
                      and from those the signal column

DailyMarket calls prepare() once after features(), so live runs and the
backtest replay read the same columns. Every input is a bar on or before
the signal bar; the trade fills at the NEXT session's open.
"""

import warnings

import numpy as np
import pandas as pd

from ..config import LeaderSignalConfig
from ..indicators import atr, close_location, ema, median_turnover
from . import Signal

TRIGGER = 'leader_pullback'


class LeaderPullbackSignalEngine:

    def __init__(self, cfg=None):
        self.cfg = cfg or LeaderSignalConfig()

    def features(self, df):
        c = self.cfg
        d = df.copy()
        d['datetime'] = pd.to_datetime(d['datetime'])
        close = d['close'].astype(float)
        d['ema_fast'] = ema(close, c.pullback_ema)
        d['ema_mid'] = ema(close, c.mid_ema)
        d['ema_trend'] = ema(close, c.trend_ema)
        d['atr'] = atr(d, c.atr_period)
        d['turnover'] = median_turnover(d, 20)
        d['clv'] = close_location(d)
        bar_no = np.arange(len(d))
        d['liquid'] = ((bar_no >= c.min_bars - 1) & (close >= c.min_price)
                       & (d['turnover'] >= c.min_turnover_inr) & np.isfinite(close))
        d['mom'] = close.shift(c.mom_skip) / close.shift(c.mom_lookback) - 1.0
        d['pullback'] = (d['low'] <= d['ema_fast']) & (close > d['ema_fast']) & (close > d['ema_mid'])
        dist = (c.stop_atr_mult * d['atr']).clip(lower=c.min_stop_pct * close, upper=c.max_stop_pct * close)
        d['stop'] = close - dist
        d['trend_aligned'] = d['ema_mid'] > d['ema_trend']
        d['strong_close'] = d['clv'] >= c.strong_clv
        # Filled in by prepare(); until then nothing signals.
        d['leader_pct'] = np.nan
        d['market_ok'] = False
        d['top_leader'] = False
        d['signal'] = False
        return d

    def prepare(self, feats, dates=None):
        """The cross-sectional columns, in place, for every stock in `feats`
        ({symbol: features indexed by datetime}) on every session in `dates`
        (the index's sessions; defaults to the union of the stocks' dates)."""
        c = self.cfg
        if not feats:
            return feats
        dates = (pd.DatetimeIndex(dates) if dates is not None
                 else pd.DatetimeIndex(sorted(set().union(*[f.index for f in feats.values()]))))

        def wide(col):
            return pd.DataFrame({s: f[col][~f.index.duplicated(keep='last')] for s, f in feats.items()}).reindex(dates)

        close = wide('close').astype(float)
        elig = wide('liquid').fillna(False).astype(bool)
        mom = wide('mom').astype(float)
        scored = elig & np.isfinite(mom)
        pct = mom.where(scored).rank(axis=1, pct=True)
        enough = scored.sum(axis=1) >= c.min_scored
        r = (close / close.shift(1) - 1.0).clip(-c.market_clip, c.market_clip)
        held = elig.shift(1, fill_value=False)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            mr = r.where(held & np.isfinite(r)).mean(axis=1)
        market = (1.0 + mr.fillna(0.0)).cumprod()
        market_ok = market > market.rolling(c.market_sma, min_periods=c.market_sma).mean()

        for s, f in feats.items():
            p = pct[s].reindex(f.index)
            ok = market_ok.reindex(f.index).fillna(False).astype(bool) & enough.reindex(f.index).fillna(False)
            f['leader_pct'] = p.to_numpy()
            f['market_ok'] = ok.to_numpy()
            lead = (p >= 1.0 - c.leader_frac).fillna(False).to_numpy()
            f['top_leader'] = (p >= 1.0 - c.top_frac).fillna(False).to_numpy()
            f['signal'] = (f['liquid'].astype(bool).to_numpy() & lead & f['pullback'].fillna(False).to_numpy()
                           & f['market_ok'].to_numpy() & np.isfinite(f['stop'].to_numpy()))
        return feats

    def scan(self, universe, asof=None, dates=None):
        feats = {s: self.features(df).set_index('datetime') for s, df in universe.items()
                 if df is not None and len(df) >= 30}
        if not feats:
            return []
        self.prepare(feats, dates)
        if asof is None:
            asof = max(f.index[-1] for f in feats.values())
        return self.signals_from_features(feats, asof)

    def signals_from_features(self, feats, asof):
        asof = pd.Timestamp(asof)
        out = []
        for sym, f in feats.items():
            if asof not in f.index:
                continue
            last = f.loc[asof]
            if isinstance(last, pd.DataFrame):
                last = last.iloc[-1]
            if not bool(last['signal']):
                continue
            out.append(Signal(
                symbol=sym, mode='swing', side='LONG', trigger=TRIGGER, asof=asof,
                ref_price=float(last['close']), stop=float(last['stop']), atr=float(last['atr']),
                score=float(np.nan_to_num(last['mom'], nan=0.0)),
                features={'mom_12_1': round(float(last['mom']), 4),
                          'leader_pct': round(float(last['leader_pct']), 4),
                          'pct_above_ema20': round(float(last['close'] / last['ema_fast'] - 1), 4),
                          'clv': round(float(last['clv']), 2),
                          'turnover_cr': round(float(last['turnover']) / 1e7, 1),
                          'trend_aligned': bool(last['trend_aligned']),
                          'top_leader': bool(last['top_leader']),
                          'strong_close': bool(last['strong_close'])}))
        return sorted(out, key=lambda s: -s.score)
