"""E1 — swing (CNC) on post-results drift in a momentum leader, held 40 sessions.

The rules and why each is there are in config.EarningsSignalConfig. Two
steps, like L1, because the reaction and the leader rank need the whole
market at once:

  features(df)        per stock: liquidity, 12-1 momentum, EMAs, ATR, the stop
  prepare(feats, d)   across stocks, per session: the momentum percentile
                      among liquid stocks, the equal-weight market, each
                      result's day-0 session (from the NSE calendar), its
                      reaction (EAR) and from those the signal column

The day-0 dating is research/earnings_lab.event_sessions itself, so a result
is dated here exactly as the backtests dated it. Every input is a bar on or
before day 1; the trade fills at day 2's open. With no calendar (the feed
failed), nothing signals.
"""

import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ..config import EarningsSignalConfig
from ..indicators import atr, ema, median_turnover
from . import Signal

TRIGGER = 'earnings_drift'


class EarningsSignalEngine:

    def __init__(self, cfg=None, calendar=None, isins=None):
        self.cfg = cfg or EarningsSignalConfig()
        self.calendar = calendar                 # DataFrame [symbol, isin, when, source], or None
        self.isins = isins or {}
        self.events = pd.DataFrame(columns=['symbol', 'day0', 'day1', 'ear', 'source'])

    def features(self, df):
        c = self.cfg
        d = df.copy()
        d['datetime'] = pd.to_datetime(d['datetime'])
        close = d['close'].astype(float)
        d['ema_mid'] = ema(close, c.mid_ema)
        d['ema_trend'] = ema(close, c.trend_ema)
        d['atr'] = atr(d, c.atr_period)
        d['turnover'] = median_turnover(d, 20)
        bar_no = np.arange(len(d))
        d['liquid'] = ((bar_no >= c.min_bars - 1) & (close >= c.min_price)
                       & (d['turnover'] >= c.min_turnover_inr) & np.isfinite(close))
        d['mom'] = close.shift(c.mom_skip) / close.shift(c.mom_lookback) - 1.0
        d['stop'] = close * (1.0 - c.stop_pct)
        d['trend_aligned'] = d['ema_mid'] > d['ema_trend']
        # Filled in by prepare(); until then nothing signals.
        d['leader_pct'] = np.nan
        d['ear'] = np.nan
        d['day0'] = pd.NaT
        d['top_leader'] = False
        d['strong_reaction'] = False
        d['signal'] = False
        return d

    def prepare(self, feats, dates=None):
        """The cross-sectional columns, in place, for every stock in `feats`
        ({symbol: features indexed by datetime}) on every session in `dates`."""
        from ..research.earnings_lab import event_sessions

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
        enough = (scored.sum(axis=1) >= c.min_scored).to_numpy()
        r = (close / close.shift(1) - 1.0).clip(-c.market_clip, c.market_clip)
        held = elig.shift(1, fill_value=False)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            mr = r.where(held & np.isfinite(r)).mean(axis=1)
        market = (1.0 + mr.fillna(0.0)).cumprod().to_numpy()

        symbols = list(close.columns)
        sig = np.zeros(close.shape, dtype=bool)
        ear_w = np.full(close.shape, np.nan)
        day0_w = np.full(close.shape, np.datetime64('NaT', 'ns'), dtype='datetime64[ns]')
        rows = []
        if self.calendar is not None and len(self.calendar):
            es = event_sessions(SimpleNamespace(dates=dates, symbols=symbols), self.calendar, self.isins)
            C, E, P = close.to_numpy(), elig.to_numpy(), pct.to_numpy()
            for t0, j, src in zip(es['t0'].astype(int), es['j'].astype(int), es['source']):
                t1 = t0 + 1
                if t0 < 1 or t1 >= len(dates):
                    continue
                with np.errstate(invalid='ignore', divide='ignore'):
                    ear = (C[t1, j] / C[t0 - 1, j] - 1) - (market[t1] / market[t0 - 1] - 1)
                if not np.isfinite(ear):
                    continue
                ear_w[t1, j], day0_w[t1, j] = ear, dates[t0]
                rows.append((symbols[j], dates[t0], dates[t1], float(ear), src))
                if ear >= c.theta and E[t1, j] and enough[t1] and np.nan_to_num(P[t1, j]) >= 1.0 - c.leader_frac:
                    sig[t1, j] = True
        self.events = pd.DataFrame(rows, columns=['symbol', 'day0', 'day1', 'ear', 'source'])

        for k, s in enumerate(symbols):
            f = feats[s]
            idx = dates.get_indexer(f.index)
            ok = idx >= 0
            take = lambda a, fill: np.where(ok, a[np.clip(idx, 0, None)], fill)      # noqa: E731
            p = take(pct[s].to_numpy(), np.nan)
            f['leader_pct'] = p
            f['ear'] = take(ear_w[:, k], np.nan)
            f['day0'] = pd.to_datetime(take(day0_w[:, k], np.datetime64('NaT', 'ns')))
            f['top_leader'] = np.nan_to_num(p) >= 1.0 - c.top_frac
            f['strong_reaction'] = np.nan_to_num(f['ear'].to_numpy(dtype=float)) >= c.strong_ear
            f['signal'] = take(sig[:, k], False).astype(bool) & np.isfinite(f['stop'].to_numpy(dtype=float))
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
                score=float(last['ear']),
                features={'ear': round(float(last['ear']), 4),
                          'day0': str(pd.Timestamp(last['day0']).date()),
                          'leader_pct': round(float(last['leader_pct']), 4),
                          'mom_12_1': round(float(last['mom']), 4),
                          'turnover_cr': round(float(last['turnover']) / 1e7, 1),
                          'trend_aligned': bool(last['trend_aligned']),
                          'top_leader': bool(last['top_leader']),
                          'strong_reaction': bool(last['strong_reaction'])}))
        return sorted(out, key=lambda s: -s.score)
