"""Swing lab — why S5 loses money, and which swing design, if any, has an edge.

    python -m nsebot.research.swing_lab --out research_results

DISCOVERY ONLY, PRE-REGISTERED. Written and committed before any number in it
was seen. The fetch stops at 30 Jun 2022 (DISCOVERY_END) and every array is
cut there again before a feature is computed, so nothing from Jul 2022 on can
enter this study. That later window is sealed for one confirmatory run of the
single design this study selects (a separate, separately pre-registered
study). Known contamination, stated up front: the repository's earlier rounds
saw 2018-2026 data for other designs (round 2 tested a breakout and S4b on
Aug 2023 - Oct 2026; round 12 ran S5 on 2018-2026), so the holdout is clean for
the parameters chosen here, not for the repository's general knowledge.

WHY S5 LOST (round 12) IS THE FIRST QUESTION. Three explanations compete:
  (a) the entry is wrong — in this market a sharp fall keeps falling (news
      drift) and strength keeps rising, so a dip-buyer is on the wrong side;
  (b) the entry is fine but the exits throw the edge away (182 of 239 S5
      trades ended at the 5-session dead-trade exit);
  (c) the edge exists but is smaller than the ~0.4-0.5% a round trip costs
      (STT 0.1% on both legs + ₹15.34 DP per sale + slippage).
  Part A (event study) measures each trigger's forward return from the next
  open, raw and in excess of the equal-weight liquid market, at 1/2/5/10
  sessions, and how often a trade reaches +1R before its stop. Part B runs
  S5 with its own exits, a plain trail and a plain 10-session hold.

THE CANDIDATES (Part B grid; every value fixed before this ran, from a value
the repository already uses or a textbook default, not fitted):
  universe   every NSE stock (EQ/BE/BZ) eligible that day: price >= ₹50,
             20-session median traded value >= ₹5 cr (raw bars), >= 200 bars
  leaders    top 10% of eligible names by 12-1 momentum (B4's score)
  S5   pullback-reversal as deployed (close > EMA200, a 3-session fall >= 8%
       within the last 5 sessions, close > yesterday's high on >= 1.2x volume)
  S4B  S4b's dip: 3-session fall >= 8%, close > EMA200
  BO   breakout: close above the prior 20-session closing high, volume
       >= 1.5x its 20-session average, close > EMA50 > EMA200
  LBO  BO in a leader
  LPB  leader pullback: low <= EMA20 < close, close > EMA50
  LS5  S5 in a leader
  H52  new 52-week closing high on >= 1.5x volume
  GAP  gap-and-go: open >= 3% over yesterday's close, close >= open, volume
       >= 2x, close > EMA50 (a proxy for news / results drift)
  LVC  leader volatility-contraction breakout: close above the prior
       10-session high after a 10-session range <= 3 x ATR, volume >= 1.5x
  Entry at the next open (5 bps slippage); stop 2.5 x ATR(14) under the
  signal close, kept between 2.5% and 10% (S5's); a gap through the stop
  skips the trade. Same-day candidates rank by 12-1 momentum (S5, S4B, LS5 by
  the depth of their fall, as deployed).
  Exits, both run for every family:
    TRAIL  breakeven (+0.3% for costs) once +1R, chandelier 3 x ATR from the
           best high, 2 x ATR once +2R, out after 10 sessions (S5's, minus its
           dead-trade exit)
    HOLD   the initial stop and the 10-session time exit only
  Regime filter, both run: F0 none; F1 new entries only while the
  equal-weight index of eligible names closes above its 50-session average.
  Book: ₹50,000 sleeve (the swing allocation), 5 slots, 1.0% of equity risked
  per trade (the deployed sizing), at most 30% of equity in one name, a trade
  whose round-trip costs exceed 0.15R is skipped, Zerodha CNC charges on every
  fill, a name momentum holds or is buying that session is never bought (the
  momentum sleeve, B4 on ₹1,00,000, has priority). Circuit-locked bars do not
  fill. 9 families x 2 exits x 2 filters = 36 judged configurations.
  Reference rows, never selected: S5 with its own exits (the round-12
  replication), S4B with its own exits, and three weekly rotations on the
  same ₹50,000 (top 5 by 1-month return, top 5 by 3-month return, bottom 5
  by 5-day return) — no stops, so they cannot be the swing design, but they
  show whether short-horizon continuation or reversal exists at all.

SELECTION RULE (applied mechanically to the 36):
  R1 >= 100 closed trades, >= 30 in each half (D1 Jul 2017 - Dec 2019,
     D2 Jan 2020 - Jun 2022)
  R2 mean net return per trade > 0 with t >= 2.0
  R3 net P&L > 0 in each half
  R4 mean net return per trade still > 0 at 15 bps slippage a side
  R5 sleeve max drawdown shallower than 25% (the sleeve's own latch)
  Rank the survivors by median rolling 63-session (3-month) sleeve return.
  R6 (plateau) the leader must keep a positive mean net return per trade in
     >= 75% of its one-step neighbours (leader cut 5%/20%, breakout lookback
     10/50, volume 1.0x/2.0x or 1.5x/3.0x, stop 2.0/3.0 x ATR, time exit 5/7
     sessions — each where the family has that parameter); if not, the next
     survivor is tried. One design, or none, comes out.
  With 36 configurations, a t of 2.0 in discovery is weak evidence by
  itself; the holdout is the test. Nothing here moves money.

SHORT-RUN COMPARISON (reported for every row, judged only in the holdout
study): rolling 21/63/126-session returns — median, 10th percentile, share
positive — against the momentum sleeve (B4 on ₹1,00,000, the live design).

Known limits: delisted companies are missing (flatters every long rule);
today's NSE list, cut to companies whose NSE listing date is on or before
30 Jun 2022 (a later listing has no bars in the window); the sector cap (2 per sector) is not modelled because most
names are outside the sector map; ATR and EMAs run over the panel calendar
(a suspended day carries the last value), a little off the live per-symbol
series; the event study winsorises per-event excess returns at ±50% against
data errors.
"""

import argparse
import dataclasses
import logging
import os
import sys
import time as _time
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..costs import DEFAULT_CHARGES
from ..universe import SWING_UNIVERSE
from .diagnosis import adjusted, ca_events, rotate
from .experiments import Panel, locked_bars
from .phase5 import FETCH_START
from .phase5b import MIN_RESOLVED, ever_eligible
from .swing_wf import curve_stats

logger = logging.getLogger(__name__)

DISCOVERY_END = pd.Timestamp('2022-06-30')
DISC_FROM = pd.Timestamp('2017-07-01')
HALF = pd.Timestamp('2020-01-01')

SLEEVE, MOM_CAPITAL = 50_000.0, 100_000.0
SLIP_BPS, STRESS_BPS = 5.0, 15.0
RISK, SLOTS, CAP_PCT, COST_R = 0.010, 5, 0.30, 0.15
MIN_BARS, LEAD = 200, 0.10
STOP_MULT, MIN_STOP, MAX_STOP = 2.5, 0.025, 0.10
BE_R, BE_COST, TRAIL_ATR, TIGHT_R, TIGHT_ATR = 1.0, 0.003, 3.0, 2.0, 2.0
STAG_BARS, STAG_R = 5, 0.5
MAX_HOLD = 10
HORIZONS = (1, 2, 5, 10)
WINSOR = 0.50
MOM_N, MOM_BAND, MOM_EVERY = 10, 30, 5
ROT_N, ROT_BAND = 5, 15

MIN_TRADES, MIN_HALF, MIN_T, MAX_DD, PLATEAU = 100, 30, 2.0, 0.25, 0.75
MIN_JUDGE = 30
MIN_SCORED = 200                      # simulations start once this many names have a 12-1 score
REFETCH_PASSES, REFETCH_WAIT_S = 3, 60
FETCH_CHUNK, FETCH_PAUSE_S = 10, 2.0

FAMILIES = ('S5', 'S4B', 'BO', 'LBO', 'LPB', 'LS5', 'H52', 'GAP', 'LVC')
USES_LEAD = {'LBO', 'LPB', 'LS5', 'LVC'}
USES_LOOKBACK = {'BO', 'LBO'}
RVOL_DEFAULT = {'BO': 1.5, 'LBO': 1.5, 'H52': 1.5, 'GAP': 2.0, 'LVC': 1.5}
RVOL_NEIGHBOURS = {1.5: (1.0, 2.0), 2.0: (1.5, 3.0)}


@dataclass(frozen=True)
class Spec:
    family: str
    lead: float = LEAD
    lookback: int = 20
    rvol: float = None
    stop_mult: float = STOP_MULT

    @property
    def vol(self):
        return self.rvol if self.rvol is not None else RVOL_DEFAULT.get(self.family)


@dataclass(frozen=True)
class Exit:
    name: str
    trail: bool
    max_hold: int = MAX_HOLD
    stagnation: int = 0
    ema_target: bool = False


X_TRAIL = Exit('TRAIL', True)
X_HOLD = Exit('HOLD', False)
X_S5 = Exit('S5 own exits', True, stagnation=STAG_BARS)
X_S4B = Exit('S4b own exits', False, max_hold=7, ema_target=True)


# ═════════════════════════════════════════════════════════════════════════════
# Features — every one causal: row t uses bars <= t
# ═════════════════════════════════════════════════════════════════════════════
class Lab:
    """The discovery panel and every feature the rules use, as (T x N) arrays."""

    def __init__(self, P, Q):
        self.P, self.Q = P, Q
        self.dates, self.symbols = P.dates, P.symbols
        O, H, L, C = (pd.DataFrame(Q.a[k]) for k in ('open', 'high', 'low', 'close'))
        V = pd.DataFrame(P.a['volume'])
        prev = C.shift(1)
        tr = np.fmax(H - L, np.fmax((H - prev).abs(), (L - prev).abs()))
        atr = tr.ewm(alpha=1.0 / 14, adjust=False).mean()
        self.o, self.h, self.l, self.c = O.to_numpy(), H.to_numpy(), L.to_numpy(), C.to_numpy()
        self.atr = atr.to_numpy()
        self.atr_prev = atr.shift(1).to_numpy()
        self.e5, self.e20, self.e50, self.e200 = (C.ewm(span=n, adjust=False).mean().to_numpy()
                                                  for n in (5, 20, 50, 200))
        base = V.shift(1).rolling(20, min_periods=10).mean()
        self.rvol = (V / base.where(base > 0)).to_numpy()
        self.h_prev = H.shift(1).to_numpy()
        self._closes = C
        self._hi = {}
        self.hi252 = C.shift(1).rolling(252, min_periods=200).max().to_numpy()
        self.hh10 = H.shift(1).rolling(10, min_periods=10).max().to_numpy()
        self.base10 = (H.shift(1).rolling(10, min_periods=10).max()
                       - L.shift(1).rolling(10, min_periods=10).min()).to_numpy()
        drop3 = C / C.shift(3) - 1
        self.drop3 = drop3.to_numpy()
        self.recent_drop = drop3.shift(1).rolling(5, min_periods=1).min().to_numpy()
        with np.errstate(invalid='ignore', divide='ignore'):
            self.depth = -self.recent_drop * self.c / self.atr
            self.depth3 = -self.drop3 * self.c / self.atr
            self.gap = self.o / prev.to_numpy() - 1
        bars = np.cumsum(np.isfinite(self.c), axis=0)
        self.elig = P.liquid & (bars >= MIN_BARS) & np.isfinite(self.c)
        self.mom = (C.shift(21) / C.shift(252) - 1).to_numpy()
        self.pct = self._pct(self.mom)
        self.pct5 = self._pct((C / C.shift(5) - 1).to_numpy())
        self.r21 = (C / C.shift(21) - 1).to_numpy()
        self.r63 = (C / C.shift(63) - 1).to_numpy()
        self.rev5 = -(C / C.shift(5) - 1).to_numpy()
        self.buy_ok, self.sell_ok = locked_bars(P)
        r = (C / prev - 1).to_numpy()
        held = np.vstack([np.zeros((1, r.shape[1]), dtype=bool), self.elig[:-1]])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            mr = np.nanmean(np.where(held & np.isfinite(r), np.clip(r, -0.25, 0.25), np.nan), axis=1)
        mr = np.nan_to_num(mr)
        self.market = pd.Series(np.cumprod(1 + mr), index=self.dates)
        self.gate = (self.market > self.market.rolling(50, min_periods=50).mean()).to_numpy()
        n_scored = (self.elig & np.isfinite(self.mom)).sum(axis=1)
        ok = (self.dates >= DISC_FROM) & (n_scored >= MIN_SCORED)
        self.start = int(np.argmax(ok)) if ok.any() else len(self.dates) - 1
        self.end = len(self.dates) - 1
        self.half = int(self.dates.searchsorted(HALF))

    def _pct(self, x):
        X = np.where(self.elig & np.isfinite(x), x, np.nan)
        return pd.DataFrame(X).rank(axis=1, pct=True).to_numpy()

    def hi(self, n):
        if n not in self._hi:
            self._hi[n] = self._closes.shift(1).rolling(n, min_periods=n).max().to_numpy()
        return self._hi[n]

    def lead(self, frac):
        with np.errstate(invalid='ignore'):
            return np.nan_to_num(self.pct, nan=0.0) >= 1.0 - frac


def signals(F, spec):
    """(signal, stop, order) for a family; all (T x N), decided at the close."""
    fam = spec.family
    c = F.c
    with np.errstate(invalid='ignore'):
        trend = (c > F.e50) & (F.e50 > F.e200)
        if fam in ('S5', 'LS5'):
            s = F.elig & (c > F.e200) & (F.recent_drop <= -0.08) & (c > F.h_prev) & (F.rvol >= 1.2)
            if fam == 'LS5':
                s &= F.lead(spec.lead)
            order = F.depth
        elif fam == 'S4B':
            s = F.elig & (c > F.e200) & (F.drop3 <= -0.08)
            order = F.depth3
        elif fam in ('BO', 'LBO'):
            s = F.elig & trend & (c > F.hi(spec.lookback)) & (F.rvol >= spec.vol)
            if fam == 'LBO':
                s &= F.lead(spec.lead)
            order = F.mom
        elif fam == 'LPB':
            s = F.elig & F.lead(spec.lead) & (F.l <= F.e20) & (c > F.e20) & (c > F.e50)
            order = F.mom
        elif fam == 'H52':
            s = F.elig & (c > F.hi252) & (F.rvol >= spec.vol)
            order = F.mom
        elif fam == 'GAP':
            s = F.elig & (F.gap >= 0.03) & (c >= F.o) & (F.rvol >= spec.vol) & (c > F.e50)
            order = F.mom
        elif fam == 'LVC':
            s = (F.elig & F.lead(spec.lead) & (c > F.hh10) & (F.rvol >= spec.vol)
                 & (F.base10 <= 3.0 * F.atr_prev))
            order = F.mom
        else:
            raise ValueError(f'unknown family {fam}')
        dist = np.clip(spec.stop_mult * F.atr, MIN_STOP * c, MAX_STOP * c)
    s = np.asarray(s, dtype=bool) & np.isfinite(dist)
    return s, c - dist, np.nan_to_num(order, nan=-np.inf)


# ═════════════════════════════════════════════════════════════════════════════
# The sleeve simulator
# ═════════════════════════════════════════════════════════════════════════════
TRADE_COLS = ['entry_time', 'exit_time', 'symbol', 'buy_value', 'net_pnl', 'costs', 'bars_held', 'net_ret',
              'net_r', 'exit_reason']


def simulate(F, sig, stop, order, ex, start, end, *, capital=SLEEVE, slip_bps=SLIP_BPS, risk=RISK,
             slots=SLOTS, gate=None, exclude=None):
    """One swing sleeve, session by session. Decisions at the close of t fill
    at the open of t+1; a stop fills at the stop, or at the open if the bar
    gapped through it; locked bars do not fill. Returns (equity, trades)."""
    o, h, l, c, at, e5 = F.o, F.h, F.l, F.c, F.atr, F.e5
    buy_ok, sell_ok = F.buy_ok, F.sell_ok
    slip = slip_bps / 1e4
    T, N = c.shape
    cash = float(capital)
    pos, pending_in, pending_out = {}, [], {}
    last_px = np.full(N, np.nan)
    eq = np.full(T, np.nan)
    rows = []

    def close(j, fill, t, why, bars):
        nonlocal cash
        p = pos.pop(j)
        sell = p['q'] * fill
        fee = DEFAULT_CHARGES.cnc(0.0, sell)
        cash += sell - fee
        buy = p['q'] * p['px']
        net = sell - buy - p['fee'] - fee
        rows.append((F.dates[p['t0']], F.dates[t], F.symbols[j], buy, net, p['fee'] + fee, bars,
                     net / buy, net / (p['q'] * p['R']), why))

    for t in range(start, end + 1):
        equity_prev = eq[t - 1] if t > start else float(capital)
        for j, why in list(pending_out.items()):
            if j not in pos:
                pending_out.pop(j)
                continue
            if np.isfinite(o[t, j]) and sell_ok[t, j]:
                close(j, o[t, j] * (1 - slip), t, why, t - pos[j]['t0'])
                pending_out.pop(j)
        for j, stp in pending_in:
            if len(pos) >= slots:
                break
            if j in pos or not np.isfinite(o[t, j]) or not buy_ok[t, j]:
                continue
            px = o[t, j] * (1 + slip)
            per = px - stp
            if per <= 0:
                continue                       # opened through the stop
            q = int(min(risk * equity_prev / per, CAP_PCT * equity_prev / px, 0.995 * cash / px))
            if q < 1:
                continue
            buy = q * px
            est = DEFAULT_CHARGES.cnc(buy, buy) + 2 * slip * buy
            if est > COST_R * q * per:
                continue                       # costs would eat more than 0.15R
            fee = DEFAULT_CHARGES.cnc(buy, 0.0, dp_charged=False)
            cash -= buy + fee
            pos[j] = {'q': q, 'px': px, 't0': t, 'stop': stp, 'R': per, 'best': px, 'fee': fee}
        pending_in = []
        for j in list(pos):
            p = pos[j]
            if j in pending_out:
                continue
            if np.isfinite(l[t, j]) and l[t, j] <= p['stop'] and sell_ok[t, j]:
                fill = min(o[t, j], p['stop']) if np.isfinite(o[t, j]) else p['stop']
                close(j, fill * (1 - slip), t, 'stop', t - p['t0'] + 1)
        for j, p in pos.items():
            if j in pending_out or not np.isfinite(c[t, j]):
                continue
            held = t - p['t0'] + 1
            if np.isfinite(h[t, j]):
                p['best'] = max(p['best'], h[t, j])
            if ex.trail and np.isfinite(at[t, j]):
                if p['best'] >= p['px'] + BE_R * p['R']:
                    p['stop'] = max(p['stop'], p['px'] * (1 + BE_COST))
                m = TIGHT_ATR if p['best'] >= p['px'] + TIGHT_R * p['R'] else TRAIL_ATR
                p['stop'] = max(p['stop'], p['best'] - m * at[t, j])
            why = None
            if ex.ema_target and c[t, j] > e5[t, j]:
                why = 'target'
            elif ex.stagnation and held >= ex.stagnation and c[t, j] - p['px'] < STAG_R * p['R']:
                why = 'stagnant'
            elif held >= ex.max_hold:
                why = 'time'
            if why:
                pending_out[j] = why
        last_px = np.where(np.isfinite(c[t]), c[t], last_px)
        eq[t] = cash + sum(p['q'] * last_px[j] for j, p in pos.items())
        if t + 1 > end or (gate is not None and not gate[t]):
            continue
        free = slots - len(pos) + len(pending_out)
        if free <= 0:
            continue
        cand = np.flatnonzero(sig[t] & (exclude[t] == 0 if exclude is not None else True))
        cand = [j for j in cand[np.argsort(-order[t, cand], kind='stable')] if j not in pos][:free]
        pending_in = [(j, stop[t, j]) for j in cand]
    curve = pd.Series(eq[start:end + 1], index=F.dates[start:end + 1])
    return curve, pd.DataFrame(rows, columns=TRADE_COLS)


def momentum_book(F, capital, start, slip_bps=SLIP_BPS):
    """B4 (12-1 momentum, top 10, band 30, every 5 sessions) -> (equity, held)."""
    m = F.mom.copy()
    m[:start] = np.nan
    eq, _, held = rotate(F.Q, m, F.P.liquid, n=MOM_N, band=MOM_BAND, every=MOM_EVERY, capital=capital,
                         buy_ok=F.buy_ok, sell_ok=F.sell_ok, log=True, slippage_bps=slip_bps)
    return eq.iloc[start:], held


def rotation(F, score, start, gate=None, exclude=None, slip_bps=SLIP_BPS):
    m = np.where(F.elig, score, np.nan)
    m[:start] = np.nan
    bf = np.ones(m.shape, dtype=bool)
    if gate is not None:
        bf &= gate[:, None]
    if exclude is not None:
        bf &= exclude == 0
    eq, _, held = rotate(F.Q, m, F.elig, n=ROT_N, band=ROT_BAND, every=MOM_EVERY, capital=SLEEVE,
                         buy_ok=F.buy_ok, sell_ok=F.sell_ok, buy_filter=bf, log=True, slippage_bps=slip_bps)
    return eq.iloc[start:], round_trips(F, held, start, F.end, slip_bps)


def round_trips(F, held, start, end, slip_bps):
    """Closed round trips from a rotation's held log, with charges."""
    o = F.o
    slip = slip_bps / 1e4
    rows = []
    h = held > 0
    for j in np.flatnonzero(h[start:end + 1].any(axis=0)):
        col, t = h[:, j], start
        while t <= end:
            if not col[t]:
                t += 1
                continue
            s = t
            while t + 1 <= end and col[t + 1]:
                t += 1
            e, t = t, t + 1
            if s == start or e + 1 > end or not np.isfinite(o[e + 1, j]):
                continue
            q = int(held[s, j])
            buy, sell = q * o[s, j] * (1 + slip), q * o[e + 1, j] * (1 - slip)
            fee = DEFAULT_CHARGES.cnc(buy, sell)
            rows.append((F.dates[s], F.dates[e + 1], F.symbols[j], buy, sell - buy - fee, fee, e + 1 - s,
                         (sell - buy - fee) / buy, np.nan, 'rotation'))
    return pd.DataFrame(rows, columns=TRADE_COLS)


# ═════════════════════════════════════════════════════════════════════════════
# Measures
# ═════════════════════════════════════════════════════════════════════════════
def trade_stats(t):
    if t is None or len(t) == 0:
        return {'n': 0, 'win': np.nan, 'pf': np.nan, 'mean': np.nan, 't': np.nan, 'hold': np.nan,
                'net': 0.0, 'costs': 0.0, 'mean_r': np.nan}
    net = t['net_pnl'].astype(float)
    r = t['net_ret'].astype(float)
    gains, losses = net[net > 0].sum(), -net[net < 0].sum()
    sd = r.std()
    return {'n': int(len(t)), 'win': float((net > 0).mean()), 'pf': float(gains / losses) if losses > 0 else np.inf,
            'mean': float(r.mean()), 't': float(r.mean() / (sd / np.sqrt(len(r)))) if len(r) > 1 and sd > 0 else np.nan,
            'hold': float(t['bars_held'].astype(float).mean()), 'net': float(net.sum()),
            'costs': float(t['costs'].astype(float).sum()),
            'mean_r': float(t['net_r'].astype(float).mean()) if t['net_r'].notna().any() else np.nan}


def rolling(eq, k):
    v = pd.Series(eq).dropna().to_numpy()
    if len(v) <= k:
        return {'med': np.nan, 'p10': np.nan, 'pos': np.nan}
    r = v[k:] / v[:-k] - 1
    return {'med': float(np.median(r)), 'p10': float(np.percentile(r, 10)), 'pos': float((r > 0).mean())}


def halves(F, trades):
    if trades is None or len(trades) == 0:
        return 0.0, 0.0, 0, 0
    x = pd.to_datetime(trades['exit_time'])
    a, b = trades[x < HALF], trades[x >= HALF]
    return float(a['net_pnl'].sum()), float(b['net_pnl'].sum()), len(a), len(b)


def measure(F, curve, trades, stress_trades=None):
    s = trade_stats(trades)
    d1, d2, n1, n2 = halves(F, trades)
    out = dict(s, d1=d1, d2=d2, n1=n1, n2=n2, **{f'c_{k}': v for k, v in curve_stats(curve).items()})
    for k in (21, 63, 126):
        for kk, v in rolling(curve, k).items():
            out[f'r{k}_{kk}'] = v
    out['stress'] = trade_stats(stress_trades)['mean'] if stress_trades is not None else np.nan
    return out


def rules(m):
    """R1-R5 of the selection rule -> list of the rules that failed."""
    failed = []
    if not (m['n'] >= MIN_TRADES and m['n1'] >= MIN_HALF and m['n2'] >= MIN_HALF):
        failed.append('R1')
    if not (_ok(m['mean']) and m['mean'] > 0 and _ok(m['t']) and m['t'] >= MIN_T):
        failed.append('R2')
    if not (m['d1'] > 0 and m['d2'] > 0):
        failed.append('R3')
    if not (_ok(m['stress']) and m['stress'] > 0):
        failed.append('R4')
    if not (_ok(m['c_maxdd']) and m['c_maxdd'] > -MAX_DD):
        failed.append('R5')
    return failed


def neighbours(spec, ex):
    out = []
    if spec.family in USES_LEAD:
        out += [(f'leaders top {int(x * 100)}%', dataclasses.replace(spec, lead=x), ex) for x in (0.05, 0.20)]
    if spec.family in USES_LOOKBACK:
        out += [(f'{n}-session high', dataclasses.replace(spec, lookback=n), ex) for n in (10, 50)]
    if spec.vol is not None:
        out += [(f'volume {v:g}x', dataclasses.replace(spec, rvol=v), ex) for v in RVOL_NEIGHBOURS[spec.vol]]
    out += [(f'stop {m:g} x ATR', dataclasses.replace(spec, stop_mult=m), ex) for m in (2.0, 3.0)]
    out += [(f'time exit {n}', spec, dataclasses.replace(ex, max_hold=n)) for n in (5, 7)]
    return out


# ═════════════════════════════════════════════════════════════════════════════
# Part A — event study
# ═════════════════════════════════════════════════════════════════════════════
def forward(F):
    """k -> (T x N) return from the next open to the close k sessions later,
    and the equal-weight eligible market's return over the same window."""
    out = {}
    T = F.c.shape[0]
    for k in HORIZONS:
        fwd = np.full(F.c.shape, np.nan)
        with np.errstate(invalid='ignore', divide='ignore'):
            fwd[:T - k] = F.c[k:] / F.o[1:T - k + 1] - 1
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            mkt = np.nanmean(np.where(F.elig & np.isfinite(fwd), np.clip(fwd, -WINSOR, WINSOR), np.nan), axis=1)
        out[k] = (fwd, mkt)
    return out


def event_row(F, fw, mask, a, b):
    """Per-date-clustered mean excess return of events in [a, b) at each horizon."""
    res = {}
    for k in HORIZONS:
        fwd, mkt = fw[k]
        m = mask.copy()
        m[:a] = False
        m[b:] = False
        m &= np.isfinite(fwd)
        tt, jj = np.nonzero(m)
        if len(tt) == 0:
            res[k] = (np.nan, np.nan, np.nan, np.nan, 0)
            continue
        raw = np.clip(fwd[tt, jj], -WINSOR, WINSOR)
        ex = np.clip(fwd[tt, jj] - mkt[tt], -WINSOR, WINSOR)
        by = pd.Series(ex).groupby(tt).mean()
        sd = by.std()
        res[k] = (float(by.mean()), float(by.mean() / (sd / np.sqrt(len(by)))) if len(by) > 1 and sd > 0 else np.nan,
                  float(raw.mean()), float((raw > 0).mean()), int(len(tt)))
    return res


def path_row(F, sig, stop, a, b, horizon=MAX_HOLD):
    """Of events entered at the next open with the family's stop (a gap
    through the stop skips the event, as the sleeve does): the share that
    reached +1R before the stop within `horizon` sessions (a stop and a
    target on the same bar count as the stop), the share stopped first, and
    the mean move from entry to the close at the horizon, all in units of
    the planned risk R = signal close - stop."""
    o, h, l, c = F.o, F.h, F.l, F.c
    T = c.shape[0]
    tt, jj = np.nonzero(sig[a:b])
    tt = tt + a
    win = lose = n = 0
    end_r = []
    for t, j in zip(tt, jj):
        if t + horizon >= T:
            continue
        e = o[t + 1, j]
        R = c[t, j] - stop[t, j]                 # the planned risk: a gap toward the stop must not shrink it
        if not np.isfinite(e) or not np.isfinite(R) or R <= 0 or e <= stop[t, j]:
            continue
        n += 1
        for d in range(t + 1, t + 1 + horizon):
            if np.isfinite(l[d, j]) and l[d, j] <= stop[t, j]:
                lose += 1
                break
            if np.isfinite(h[d, j]) and h[d, j] >= e + R:
                win += 1
                break
        x = c[t + horizon, j]
        if np.isfinite(x):
            end_r.append((x - e) / R)
    if n == 0:
        return {'n': 0, 'up': np.nan, 'down': np.nan, 'end_r': np.nan}
    return {'n': n, 'up': win / n, 'down': lose / n, 'end_r': float(np.mean(end_r)) if end_r else np.nan}


# ═════════════════════════════════════════════════════════════════════════════
# The study
# ═════════════════════════════════════════════════════════════════════════════
def build(raw, index_df):
    """Panel from frames cut at DISCOVERY_END (again: the fetch already stops there)."""
    cut = {s: d[pd.to_datetime(d['datetime']) <= DISCOVERY_END] for s, d in raw.items()}
    index_df = index_df[pd.to_datetime(index_df['datetime']) <= DISCOVERY_END]
    idx_dates = pd.DatetimeIndex(pd.to_datetime(index_df['datetime']))
    broad = {s: d for s, d in cut.items() if len(d) and ever_eligible(d)}
    on_index = {s: d[pd.to_datetime(d['datetime']).isin(idx_dates)].reset_index(drop=True) for s, d in broad.items()}
    P = Panel({s: d for s, d in on_index.items() if len(d) >= 60})
    Q = adjusted(P, ca_events(P))
    return Lab(P, Q)


def gentle_fetch(symbols, start, end, chunk=FETCH_CHUNK, pause_s=FETCH_PAUSE_S):
    """phase5.fetch_range, but one ticker at a time in small batches with a
    pause: forty parallel requests a batch is what Yahoo rate-limited."""
    import yfinance as yf

    from ..data import YahooProvider, sanitize, to_yahoo
    prov, out = YahooProvider(), {}
    symbols = list(dict.fromkeys(symbols))
    for i in range(0, len(symbols), chunk):
        tickers = [to_yahoo(s) for s in symbols[i:i + chunk]]
        raw = prov._with_retry(
            lambda: yf.download(tickers=tickers, start=start, end=end, interval='1d', group_by='ticker',
                                auto_adjust=True, threads=False, progress=False),
            what=f'batch {i // chunk + 1}')
        for sym, frame in YahooProvider._split(raw, tickers).items():
            clean = sanitize(frame, is_index=sym.startswith('^'))
            if clean is not None:
                out[sym] = clean
        _time.sleep(pause_s)
    return out


def listed_by(text, cutoff, series=('EQ', 'BE', 'BZ')):
    """Symbols in EQUITY_L.csv `text` listed on or before `cutoff` (a symbol
    whose date cannot be read is kept). None if the text is not the list."""
    import io
    try:
        df = pd.read_csv(io.StringIO(text))
    except Exception:
        return None
    df.columns = [str(c).strip().upper() for c in df.columns]
    if 'SYMBOL' not in df.columns or 'SERIES' not in df.columns:
        return None
    df = df[df['SERIES'].astype(str).str.strip().isin(series)]
    if 'DATE OF LISTING' in df.columns:
        when = pd.to_datetime(df['DATE OF LISTING'].astype(str).str.strip(), format='%d-%b-%Y', errors='coerce')
        df = df[when.isna() | (when <= cutoff)]
    return sorted({str(x).strip() for x in df['SYMBOL'].dropna() if str(x).strip()})


def dated_list(out_dir):
    """(symbols listed by DISCOVERY_END, note): a company listed later has no
    bars in the window, so it is neither fetched nor counted as missing."""
    from ..listing import MIN_SYMBOLS, SOURCES, _get_text, nse_equities
    for url in SOURCES:
        text = _get_text(url)
        syms = listed_by(text, DISCOVERY_END) if text else None
        if syms and len(syms) >= MIN_SYMBOLS:
            return syms, f'NSE EQUITY_L, listed by {DISCOVERY_END.date()} ({len(syms)} symbols, EQ/BE/BZ)'
    syms, note = nse_equities(os.path.join(out_dir, 'nse_equity_list.json'))
    return syms, note + ' — listing dates unavailable, so later listings count as missing'


def patient(fetch, symbols, start, end, passes=REFETCH_PASSES, wait_s=REFETCH_WAIT_S):
    """fetch(), then re-ask for whatever is missing after a growing pause.
    yfinance logs a rate-limited ticker and returns without it instead of
    raising, so the provider's own retry never fires (run 48732291866 lost
    62% of the list that way). A symbol listed after the window has no bars
    and stays missing; that costs one quick request per pass."""
    got = dict(fetch(symbols, start, end))
    for k in range(passes):
        missing = [s for s in symbols if s not in got]
        if not missing:
            break
        logger.info(f'  re-fetch {k + 1}/{passes}: {len(missing)} symbols missing, waiting {wait_s * (k + 1)}s')
        _time.sleep(wait_s * (k + 1))
        got.update(fetch(missing, start, end))
    return got


def evaluate(F, spec, ex, filt, exclude, stress=True):
    sig, stop, order = signals(F, spec)
    gate = F.gate if filt == 'F1' else None
    curve, trades = simulate(F, sig, stop, order, ex, F.start, F.end, gate=gate, exclude=exclude)
    st = None
    if stress:
        _, st = simulate(F, sig, stop, order, ex, F.start, F.end, gate=gate, exclude=exclude, slip_bps=STRESS_BPS)
    return curve, trades, measure(F, curve, trades, st)


def run(out_dir, fetch=None, get_list=None, primary=None):
    from ..universe import INDEX_SYMBOL

    fetch = fetch or gentle_fetch
    primary = list(primary or SWING_UNIVERSE)
    os.makedirs(out_dir, exist_ok=True)
    end = (DISCOVERY_END + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    listed, note = (get_list or (lambda: dated_list(out_dir)))()
    symbols = list(dict.fromkeys(list(listed) + primary))
    logger.info(f'fetching {len(symbols)} symbols, {FETCH_START} to {end} (discovery only)')
    raw = patient(fetch, symbols, FETCH_START, end)
    index_df = patient(fetch, [INDEX_SYMBOL], FETCH_START, end)[INDEX_SYMBOL]
    resolved = sum(1 for x in listed if x in raw) / max(len(listed), 1)
    core = sum(1 for x in primary if x in raw) / max(len(primary), 1)
    F = build(raw, index_df)
    assert F.dates[-1] <= DISCOVERY_END, 'holdout data leaked into discovery'
    logger.info(f'panel {len(F.symbols)} symbols x {len(F.dates)} sessions, {F.dates[0].date()} to '
                f'{F.dates[-1].date()}; simulating from {F.dates[F.start].date()}')

    mom_eq, mom_held = momentum_book(F, MOM_CAPITAL, F.start)
    mom15_eq, _ = momentum_book(F, 150_000.0, F.start)
    exclude = np.zeros(mom_held.shape, dtype=np.int8)
    exclude[:] = mom_held > 0
    exclude[:-1] |= (mom_held[1:] > 0)

    logger.info('Part A: event study')
    fw = forward(F)
    families = {}
    for fam in FAMILIES:
        families[fam] = signals(F, Spec(fam))
    extra = {'LEAD all leaders (top 10% 12-1), every day': F.elig & F.lead(LEAD),
             'W5 top 10% by 5-session return': F.elig & (np.nan_to_num(F.pct5) >= 0.9),
             'L5 bottom 10% by 5-session return': F.elig & (np.nan_to_num(F.pct5, nan=1.0) <= 0.1)}
    ev = {}
    for name, (sig, stop, _) in families.items():
        ev[name] = (event_row(F, fw, sig, F.start, F.end + 1), event_row(F, fw, sig, F.start, F.half),
                    event_row(F, fw, sig, F.half, F.end + 1), path_row(F, sig, stop, F.start, F.end + 1))
    for name, mask in extra.items():
        ev[name] = (event_row(F, fw, mask, F.start, F.end + 1), event_row(F, fw, mask, F.start, F.half),
                    event_row(F, fw, mask, F.half, F.end + 1), None)

    logger.info('Part B: the grid')
    grid = []
    for fam in FAMILIES:
        for ex in (X_TRAIL, X_HOLD):
            for filt in ('F0', 'F1'):
                curve, trades, m = evaluate(F, Spec(fam), ex, filt, exclude)
                m['failed'] = rules(m)
                grid.append({'label': f'{fam} · {ex.name} · {filt}', 'spec': Spec(fam), 'exit': ex, 'filt': filt,
                             'curve': curve, 'trades': trades, 'm': m})
    refs = []
    for spec, ex in ((Spec('S5'), X_S5), (Spec('S4B'), X_S4B)):
        curve, trades, m = evaluate(F, spec, ex, 'F0', exclude)
        refs.append({'label': f'{spec.family} · {ex.name} · F0', 'curve': curve, 'trades': trades, 'm': m})
    for name, score in (('ROT1M top 5 by 1-month return', F.r21), ('ROT3M top 5 by 3-month return', F.r63),
                        ('REV5 bottom 5 by 5-session return', F.rev5)):
        for filt in ('F0', 'F1'):
            curve, trades = rotation(F, score, F.start, gate=F.gate if filt == 'F1' else None, exclude=exclude)
            _, st = rotation(F, score, F.start, gate=F.gate if filt == 'F1' else None, exclude=exclude,
                             slip_bps=STRESS_BPS)
            refs.append({'label': f'{name} · {filt}', 'curve': curve, 'trades': trades,
                         'm': measure(F, curve, trades, st)})

    logger.info('Selection')
    survivors = sorted([g for g in grid if not g['m']['failed']], key=lambda g: -_z(g['m']['r63_med']))
    tried, pick = [], None
    for g in survivors[:3]:
        rows = []
        for label, spec, ex in neighbours(g['spec'], g['exit']):
            _, _, m = evaluate(F, spec, ex, g['filt'], exclude, stress=False)
            rows.append((label, m))
        share = np.mean([_ok(m['mean']) and m['mean'] > 0 for _, m in rows]) if rows else 0.0
        tried.append((g, rows, share))
        if share >= PLATEAU:
            pick = g
            break

    md = report(F, note, resolved, core, len(listed), ev, grid, refs, survivors, tried, pick, mom_eq, mom15_eq)
    _save(out_dir, md, grid, pick)
    return md


# ═════════════════════════════════════════════════════════════════════════════
# Report
# ═════════════════════════════════════════════════════════════════════════════
def report(F, note, resolved, core, n_listed, ev, grid, refs, survivors, tried, pick, mom_eq, mom15_eq):
    d0, d1 = F.dates[F.start].date(), F.dates[F.end].date()
    hurdle = {v: (DEFAULT_CHARGES.cnc(v, v) / v + 2 * SLIP_BPS / 1e4) for v in (7_000, 10_000)}
    md = ['# Swing lab — why S5 loses, and which swing design has an edge (DISCOVERY ONLY)', '',
          f'**Pre-registered** (module docstring, committed before this run). Universe list: {note}; '
          f'{resolved:.0%} of {n_listed} listed symbols returned data, {core:.0%} of the live 260-name swing '
          f'list (which includes later listings). Panel: {len(F.symbols)} ever-liquid '
          f'names. Window {d0} → {d1}; halves split at {HALF.date()}. Data after {DISCOVERY_END.date()} was '
          'never fetched. Costs: Zerodha CNC charges on every fill + 5 bps slippage a side. A round trip '
          f'costs {hurdle[7_000]:.2%} of a ₹7,000 position and {hurdle[10_000]:.2%} of a ₹10,000 one '
          '(the ₹15.34 DP charge per sale is a flat fee) — the hurdle every swing trade has to clear.', '']
    if resolved < MIN_RESOLVED:
        md += [f'**NOT JUDGED: only {resolved:.0%} of listed symbols returned data.**', '']

    md += ['## A · Event study: what happens after each trigger', '',
           'Entry at the next open. "Excess" is over the equal-weight eligible market in the same window, '
           'averaged per date first (t over dates); "raw" is the plain return a long-only sleeve earns before '
           'costs. Per-event returns winsorised at ±50%.', '',
           '| trigger | events | excess 1d | 2d | 5d | 10d | t 10d | raw 10d | win 10d | excess 10d D1 | '
           'excess 10d D2 | +1R before stop | stop first | 10d close in R |',
           '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for name, (full, h1, h2, path) in ev.items():
        n = full[10][4]
        md.append(f"| {name} | {n:,} | " + ' | '.join(_pp(full[k][0]) for k in HORIZONS)
                  + f" | {_f(full[10][1])} | {_pp(full[10][2])} | {_w(full[10][3])} | {_pp(h1[10][0])} | "
                  f"{_pp(h2[10][0])} | "
                  + (f"{_w(path['up'])} | {_w(path['down'])} | {_f(path['end_r'])} |" if path else '— | — | — |'))
    md += ['', '_The stop and the +1R target are the same distance from the entry, so a trade with no edge '
               'reaches +1R first about half the time (less after gaps through the stop). Above 50% is edge._', '']

    md += ['## B · The 36 judged configurations (₹50,000 sleeve)', '',
           '| configuration | trades | win | PF | mean net/trade | t | avg hold | net ₹ | D1 ₹ | D2 ₹ | '
           '15 bps mean | CAGR | max DD | Sharpe | 1m median | 3m median | 3m p10 | 3m positive | 6m median | '
           'failed |', '|' + '---|' * 20]
    for g in grid:
        md.append(_row(g['label'], g['m'], ', '.join(g['m']['failed']) or 'passes R1–R5'))
    md += ['', 'Reference rows (never selected):', '',
           '| configuration | trades | win | PF | mean net/trade | t | avg hold | net ₹ | D1 ₹ | D2 ₹ | '
           '15 bps mean | CAGR | max DD | Sharpe | 1m median | 3m median | 3m p10 | 3m positive | 6m median | '
           'note |', '|' + '---|' * 20]
    for r in refs:
        md.append(_row(r['label'], r['m'], ''))
    for name, eq in (('MOMENTUM B4 on ₹1,00,000 (live sleeve)', mom_eq), ('MOMENTUM B4 on ₹1,50,000', mom15_eq)):
        m = measure(F, eq, None)
        md.append(_row(name, m, 'the bar to beat', trades=False))
    md += ['', f'_Trades by exit date; ⚠ = fewer than {MIN_JUDGE} closed trades. "mean net/trade" is net P&L '
               'over the rupees bought, after every charge. Rolling returns start at every session._', '']
    for r in refs[:1]:
        t = r['trades']
        if len(t):
            md += ['Exit reasons, S5 with its own exits (the round-12 design on this universe):', '',
                   '| exit | trades | net ₹ | mean net/trade | mean net R | avg hold |', '|---|---|---|---|---|---|']
            for reason, grp in t.groupby('exit_reason'):
                md.append(f"| {reason} | {len(grp)} | {grp['net_pnl'].sum():+,.0f} | {_pp(grp['net_ret'].mean())} | "
                          f"{_f(grp['net_r'].mean())} | {grp['bars_held'].mean():.1f} |")
            md.append('')

    md += ['## C · Selection', '']
    if not survivors:
        md += ['**No configuration passed R1–R5.** No swing design in this grid shows an edge after costs in '
               'discovery, so none goes to the holdout.', '']
    else:
        md += [f'{len(survivors)} of {len(grid)} passed R1–R5: ' + ', '.join(g['label'] for g in survivors) + '.', '']
        for g, rows, share in tried:
            md += [f"**{g['label']}** — neighbours positive: {share:.0%} (needs {PLATEAU:.0%})", '',
                   '| neighbour | trades | mean net/trade | t | net ₹ | D1 ₹ | D2 ₹ | max DD | 3m median |',
                   '|---|---|---|---|---|---|---|---|---|']
            for label, m in rows:
                md.append(f"| {label} | {_n(m['n'])} | {_pp(m['mean'])} | {_f(m['t'])} | {m['net']:+,.0f} | "
                          f"{m['d1']:+,.0f} | {m['d2']:+,.0f} | {_p(m['c_maxdd'])} | {_p(m['r63_med'])} |")
            md.append('')
        md += [f"**Selected: {pick['label']}.** It goes to the sealed holdout as one pre-registered design."
               if pick else '**No survivor held up across its neighbours: nothing is selected.**', '']
    return '\n'.join(md)


def _row(label, m, tail, trades=True):
    t = (f"{_n(m['n'])} | {_w(m['win'])} | {_f(m['pf'])} | {_pp(m['mean'])} | {_f(m['t'])} | {_f(m['hold'])} | "
         f"{m['net']:+,.0f} | {m['d1']:+,.0f} | {m['d2']:+,.0f} | {_pp(m['stress'])} | ") if trades \
        else '— | — | — | — | — | — | — | — | — | — | '
    return (f"| {label} | {t}{_p(m['c_cagr'])} | {_p(m['c_maxdd'])} | {_f(m['c_sharpe'])} | {_p(m['r21_med'])} | "
            f"{_p(m['r63_med'])} | {_p(m['r63_p10'])} | {_w(m['r63_pos'])} | {_p(m['r126_med'])} | {tail} |")


def _ok(x):
    return x is not None and np.isfinite(x)


def _z(x):
    return x if _ok(x) else -np.inf


def _p(v):
    return '—' if not _ok(v) else f'{v * 100:+.1f}%'


def _pp(v):
    return '—' if not _ok(v) else f'{v * 100:+.2f}%'


def _f(v):
    if v is not None and v == np.inf:
        return '∞'
    return '—' if not _ok(v) else f'{v:.2f}'


def _w(v):
    return '—' if not _ok(v) else f'{v * 100:.0f}%'


def _n(n):
    return f'{n} ⚠' if n < MIN_JUDGE else f'{n:,}'


def _save(out_dir, md, grid, pick):
    with open(os.path.join(out_dir, 'SWING_LAB.md'), 'w') as fh:
        fh.write(md + '\n')
    if pick is not None:
        try:
            pick['trades'].to_csv(os.path.join(out_dir, 'swing_lab_pick_trades.csv'), index=False)
        except OSError as e:
            logger.warning(f'csv not written: {e}')
    step = os.environ.get('GITHUB_STEP_SUMMARY')
    if step:
        with open(step, 'a') as fh:
            fh.write(md + '\n')
    print(md)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='research_results')
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s', stream=sys.stdout)
    run(args.out)


if __name__ == '__main__':
    main()
