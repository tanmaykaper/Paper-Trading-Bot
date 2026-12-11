"""S5 — swing (CNC) pullback-reversal inside a long-term uptrend.

The revival design for the swing sleeve (Dec 2026), pre-registered with its
walk-forward study (nsebot/research/swing_wf.py). It keeps what the research
says carries the edge in this universe — a sharp short-term fall inside a
long-term uptrend tends to recover (S4b, RESEARCH round 2) — but waits for
buyers to show up before entering, and holds the bounce for 2-10 sessions
under a trailing stop instead of selling the first close above EMA-5:

  1 LIQUID     price >= ₹50, 20-session median traded value >= ₹5 cr,
               >= 200 bars of history
  2 UPTREND    close > EMA-200
  3 PULLBACK   a 3-session fall of >= 8% (S4b's trigger) completed within
               the 5 sessions BEFORE today
  4 TRIGGER    today closes above yesterday's high, on volume >= 1.2x its
               20-session average (a reversal bar on expanding volume)
  STOP         2.5 x ATR(14) below today's close, kept between 2.5% and 10%
  QUALITY      three points for the conviction tier (risk/conviction.py):
               EMA-50 > EMA-200 · volume >= 1.5x · close in the top quarter
               of the bar's range

Ranking inside a tier: the depth of the preceding fall in ATR units, as S4b
ranked (deeper falls rebounded more in round 2). Every input is a bar on or
before the signal bar; the trade fills at the NEXT session's open.
"""

import numpy as np
import pandas as pd

from ..config import PullbackSignalConfig
from ..indicators import atr, close_location, ema, median_turnover, relative_volume
from . import Signal


class PullbackSignalEngine:

    def __init__(self, cfg=None):
        self.cfg = cfg or PullbackSignalConfig()

    def features(self, df):
        c = self.cfg
        d = df.copy()
        d['datetime'] = pd.to_datetime(d['datetime'])
        close = d['close'].astype(float)
        d['ema_trend'] = ema(close, c.trend_ema)
        d['ema_mid'] = ema(close, c.mid_ema)
        d['atr'] = atr(d, c.atr_period)
        d['turnover'] = median_turnover(d, 20)
        d['rvol'] = relative_volume(d['volume'].astype(float), c.rvol_window)
        d['clv'] = close_location(d)
        drop = close / close.shift(c.drop_lookback) - 1.0
        d['drop'] = drop
        # Deepest 3-session fall in the window ending YESTERDAY: the pullback
        # is complete before the reversal bar.
        d['recent_drop'] = drop.shift(1).rolling(c.setup_window, min_periods=1).min()
        bar_no = np.arange(len(d))
        d['liquid'] = ((bar_no >= c.min_bars - 1) & (close >= c.min_price)
                       & (d['turnover'] >= c.min_turnover_inr))
        d['uptrend'] = close > d['ema_trend']
        d['pullback'] = d['recent_drop'] <= -c.drop_pct
        d['trigger'] = (close > d['high'].shift(1)) & (d['rvol'] >= c.trigger_rvol)
        d['signal'] = d['liquid'] & d['uptrend'] & d['pullback'] & d['trigger']
        dist = (c.stop_atr_mult * d['atr']).clip(lower=c.min_stop_pct * close, upper=c.max_stop_pct * close)
        d['stop'] = close - dist
        d['depth_atr'] = (-d['recent_drop'] * close) / d['atr'].replace(0, np.nan)
        d['trend_aligned'] = d['ema_mid'] > d['ema_trend']
        d['strong_volume'] = d['rvol'] >= c.strong_rvol
        d['strong_close'] = d['clv'] >= c.strong_clv
        return d

    def scan(self, universe, asof=None):
        feats = {s: self.features(df).set_index('datetime') for s, df in universe.items()
                 if df is not None and len(df) >= 30}
        if not feats:
            return []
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
                symbol=sym, mode='swing', side='LONG', trigger='pullback_reversal', asof=asof,
                ref_price=float(last['close']), stop=float(last['stop']), atr=float(last['atr']),
                score=float(np.nan_to_num(last['depth_atr'], nan=0.0)),
                features={'recent_drop': round(float(last['recent_drop']), 4),
                          'depth_atr': round(float(np.nan_to_num(last['depth_atr'], nan=0.0)), 2),
                          'rvol': round(float(np.nan_to_num(last['rvol'], nan=0.0)), 2),
                          'clv': round(float(last['clv']), 2),
                          'pct_above_ema200': round(float(last['close'] / last['ema_trend'] - 1), 4),
                          'turnover_cr': round(float(last['turnover']) / 1e7, 1),
                          'trend_aligned': bool(last['trend_aligned']),
                          'strong_volume': bool(last['strong_volume']),
                          'strong_close': bool(last['strong_close'])}))
        return sorted(out, key=lambda s: -s.score)
